import json
import re
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent.market_analysis as market_analysis
from agent.market_analysis import market_analysis_node
from agent.state import AgentState
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    HiringOutlook,
    JobSearchCriteria,
    MarketBrief,
    MarketRecommendations,
    NormalizedJobPosting,
    RunNotes,
)


def make_posting(job_id="posting-1", **overrides):
    values = {
        "job_id": job_id,
        "title": "Data Analyst",
        "company": "Example Employer",
        "location": "Example City",
        "description": "Python and SQL experience.",
        "posting_date": date(2026, 12, 1),
    }
    values.update(overrides)
    return NormalizedJobPosting(**values)


def make_llm_brief(**overrides):
    values = {
        "summary": (
            "The fetched sample includes several dated postings for this role. "
            "Salary and skill evidence varies across the supplied records."
        ),
        "recommendations": [
            MarketRecommendations(
                suggested_job_title="Data Analyst",
                priority_skills=["Python"],
            )
        ],
        "hiring_outlook": HiringOutlook(
            outlook="Competitive",
            reason="Posting evidence supports a cautious interpretation.",
        ),
        "run_notes": RunNotes(),
    }
    values.update(overrides)
    return MarketBrief(**values)


class FakeStructuredModel:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        if self.error is not None:
            raise self.error
        return self.result


class FakeChatModel:
    def __init__(self, result=None, error=None):
        self.structured = FakeStructuredModel(result=result, error=error)
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self.structured


def install_llm(monkeypatch, result=None, error=None):
    model = FakeChatModel(result=result, error=error)
    monkeypatch.setattr(market_analysis, "get_chat_model", Mock(return_value=model))
    return model


def sufficient_state(postings, **overrides) -> AgentState:
    state: AgentState = {
        "postings": postings,
        "search_status": "completed",
        "data_status": "sufficient",
        "target_postings": 2,
        "target_reached": len(postings) >= 2,
        "search_warnings": ["Dummy search warning."],
        "search_attempts": 1,
        "searches_performed": 1,
        "skipped_count": 0,
        "validated_criteria": JobSearchCriteria(
            role="Data Analyst",
            location="Example City",
            country_code="IN",
        ),
        "clarification_questions": ["Which role level?"],
        "clarification_answers": ["Mid-level."],
    }
    state.update(overrides)
    return state


def salary_group(
    prefix,
    currency,
    period,
    count,
    *,
    predicted=False,
    base=Decimal("50000"),
):
    return [
        make_posting(
            f"{prefix}-{index}",
            salary_min=base + index,
            salary_max=base + index + Decimal("20000"),
            salary_currency=currency,
            salary_period=period,
            salary_is_predicted=predicted,
        )
        for index in range(count)
    ]


def test_sufficient_target_reaching_results_create_validated_brief(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [make_posting("one"), make_posting("two")]

    update = market_analysis_node(sufficient_state(postings))

    assert update["workflow_status"] == "completed"
    assert update["market_brief"].run_notes.postings_analysed == 2
    assert update["market_brief"].hiring_outlook.outlook == "Competitive"
    assert update["demand_analysis"]["posting_count"] == 2
    assert update["market_brief"].run_notes.questions_asked == [
        "Which role level?"
    ]
    assert update["market_brief"].run_notes.answers_received == ["Mid-level."]


def test_sufficient_partial_results_are_analysed(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    state = sufficient_state([make_posting()], target_reached=False)

    update = market_analysis_node(state)

    assert update["workflow_status"] == "completed"
    assert update["market_brief"].run_notes.postings_analysed == 1


def test_zero_postings_are_below_threshold_without_fabricating_a_brief(monkeypatch):
    model = install_llm(monkeypatch, make_llm_brief())

    update = market_analysis_node(sufficient_state([]))
    warning = market_analysis._small_sample_warning(0)

    assert market_analysis.MIN_POSTINGS_FOR_REPRESENTATIVE_MARKET_SUMMARY == 10
    assert warning is not None
    assert "0 unique job postings were analysed" in warning
    assert "too small to represent the wider hiring market" in warning
    assert "preliminary observations, not market-wide conclusions" in warning
    assert update == {}
    assert model.structured.messages is None


@pytest.mark.parametrize("posting_count", [1, 9])
def test_small_samples_include_deterministic_warning_in_json_and_markdown(
    monkeypatch,
    posting_count,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(f"posting-{index}")
        for index in range(posting_count)
    ]
    postings.append(
        make_posting(
            "posting-0",
            title="Duplicate should not affect analysed count",
            company="Duplicate Employer",
        )
    )

    update = market_analysis_node(sufficient_state(postings))
    brief = update["market_brief"]
    warning = market_analysis._small_sample_warning(posting_count)
    serialized_summary = json.loads(update["json_output"])["summary"]

    assert warning is not None
    assert brief.run_notes.postings_analysed == posting_count
    assert f"Only {posting_count} unique job" in warning
    assert warning in brief.summary
    assert warning in serialized_summary
    assert warning in update["markdown_output"]


def test_three_sentence_llm_summary_stays_within_limit_with_small_sample_warning(
    monkeypatch,
):
    install_llm(
        monkeypatch,
        make_llm_brief(
            summary=(
                "The sample contains several postings. "
                "Evidence differs among those postings. "
                "The retrieved data remains limited."
            )
        ),
    )

    update = market_analysis_node(sufficient_state([make_posting()]))
    summary = update["market_brief"].summary
    sentences = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", summary.strip())
        if sentence.strip()
    ]
    warning = market_analysis._small_sample_warning(1)

    assert warning is not None
    assert warning in summary
    assert len(sentences) == 3
    assert warning in json.loads(update["json_output"])["summary"]
    assert warning in update["markdown_output"]


@pytest.mark.parametrize("posting_count", [10, 11])
def test_samples_meeting_threshold_do_not_include_small_sample_warning(
    monkeypatch,
    posting_count,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(f"posting-{index}")
        for index in range(posting_count)
    ]

    update = market_analysis_node(sufficient_state(postings))
    serialized_summary = json.loads(update["json_output"])["summary"]

    assert market_analysis._small_sample_warning(posting_count) is None
    assert update["market_brief"].run_notes.postings_analysed == posting_count
    assert "too small to represent the wider hiring market" not in (
        update["market_brief"].summary
    )
    assert "too small to represent the wider hiring market" not in serialized_summary
    assert "too small to represent the wider hiring market" not in (
        update["markdown_output"]
    )


def test_representative_summary_threshold_is_configurable(monkeypatch):
    monkeypatch.setattr(
        market_analysis,
        "MIN_POSTINGS_FOR_REPRESENTATIVE_MARKET_SUMMARY",
        3,
    )

    assert market_analysis._small_sample_warning(2) is not None
    assert market_analysis._small_sample_warning(3) is None


def test_more_than_200_postings_are_processed_in_ordered_batches(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    original_batch = market_analysis.batch_postings
    observed_lengths = []

    def recording_batch(postings):
        batches = original_batch(postings)
        observed_lengths.append([len(batch) for batch in batches])
        return batches

    monkeypatch.setattr(market_analysis, "batch_postings", recording_batch)
    postings = [
        make_posting(
            f"posting-{index}",
            posting_date=date(2026, 11, 1),
        )
        for index in range(201)
    ]

    update = market_analysis_node(sufficient_state(postings))

    assert update["demand_analysis"]["posting_count"] == 201
    assert update["analysis_batch"]["total_batches"] == 2
    assert update["analysis_batch"]["completed_batches"] == [0, 1]
    assert [200, 1] in observed_lengths


def test_salary_percentiles_are_exact_across_batch_boundaries(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(
            f"salary-{amount}",
            salary_min=Decimal(amount),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        )
        for amount in range(201)
    ]

    update = market_analysis_node(sufficient_state(postings))
    distribution = update["compensation_analysis"].salary_distributions[0]

    assert distribution.sample_count == 201
    assert distribution.p25 == Decimal("50")
    assert distribution.median == Decimal("100")
    assert distribution.p75 == Decimal("150")


def test_duplicate_ids_are_removed_before_analysis_and_first_is_preserved(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    first = make_posting("duplicate", company="First Employer")
    later = make_posting(
        "duplicate",
        company="Later Employer",
        title="Different Title",
        description="JavaScript only.",
    )

    update = market_analysis_node(sufficient_state([first, later]))

    assert update["demand_analysis"]["posting_count"] == 1
    assert update["demand_analysis"]["employer_counts"] == {"First Employer": 1}
    assert update["demand_analysis"]["title_counts"] == {"Data Analyst": 1}
    assert update["skills_analysis"].skills[0].skill == "Python"


def test_missing_descriptions_do_not_enter_skill_prevalence_denominator(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting("described", description="Python"),
        make_posting("missing-description", description=None),
    ]

    update = market_analysis_node(sufficient_state(postings))

    assert update["skills_analysis"].description_posting_count == 1
    assert update["skills_analysis"].skills[0].prevalence_percent == Decimal("100.00")


def test_missing_and_incomparable_salaries_are_disclosed_without_invention(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting("no-salary"),
        make_posting(
            "unknown-period",
            salary_min=Decimal("80000"),
            salary_currency="USD",
        ),
        make_posting(
            "unknown-currency",
            salary_max=Decimal("90000"),
            salary_period="annual",
        ),
    ]

    update = market_analysis_node(sufficient_state(postings))
    compensation = update["compensation_analysis"]

    assert compensation.salary_disclosed_postings == 2
    assert compensation.salary_distributions == []
    assert any("lacked an explicit currency or salary period" in item
               for item in compensation.limitations)
    assert update["market_brief"].recommendations[0].salary_band is None


def test_missing_posting_dates_are_reported_as_a_limitation(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())

    update = market_analysis_node(
        sufficient_state([make_posting("undated", posting_date=None)])
    )

    assert update["demand_analysis"]["posting_date_counts"] == {}
    assert any("recency could not be assessed" in item
               for item in update["run_notes"].limitations)
    assert not any("latest available posting date" in item.finding
                   for item in update["market_brief"].insights)


def test_no_employer_or_title_variation_produces_exact_counts(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting("one", company="Same Employer", title="Same Title"),
        make_posting("two", company="Same Employer", title="Same Title"),
    ]

    update = market_analysis_node(sufficient_state(postings))

    assert update["demand_analysis"]["employer_counts"] == {"Same Employer": 2}
    assert update["demand_analysis"]["title_counts"] == {"Same Title": 2}
    assert update["demand_analysis"]["posting_date_counts"] == {
        "2026-12-01": 2
    }


def test_search_warnings_postings_and_counters_are_not_overwritten(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [make_posting()]
    state = sufficient_state(postings)

    update = market_analysis_node(state)

    for preserved_key in (
        "search_warnings",
        "postings",
        "target_postings",
        "target_reached",
        "search_attempts",
        "searches_performed",
        "skipped_count",
    ):
        assert preserved_key not in update
    assert state["search_warnings"] == ["Dummy search warning."]
    assert state["postings"] == postings
    assert state["search_attempts"] == 1


@pytest.mark.parametrize(
    ("search_status", "data_status", "postings"),
    [
        ("disabled", "sufficient", [make_posting()]),
        ("failed", "sufficient", [make_posting()]),
        ("completed", "insufficient", [make_posting()]),
        ("completed", "sufficient", []),
    ],
)
def test_rejected_gates_return_no_fabricated_outputs(
    monkeypatch,
    search_status,
    data_status,
    postings,
):
    model = install_llm(monkeypatch, make_llm_brief())
    state = sufficient_state(
        postings,
        search_status=search_status,
        data_status=data_status,
    )

    update = market_analysis_node(state)

    assert update == {}
    assert model.structured.messages is None
    assert not {
        "market_brief",
        "json_output",
        "markdown_output",
    }.intersection(update)


def test_predicted_and_non_predicted_salary_groups_remain_separate(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(
            "predicted",
            salary_min=Decimal("80000"),
            salary_max=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=True,
        ),
        make_posting(
            "non-predicted",
            salary_min=Decimal("90000"),
            salary_max=Decimal("110000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
    ]

    update = market_analysis_node(sufficient_state(postings))
    groups = update["compensation_analysis"].salary_distributions

    assert [group.salary_is_predicted for group in groups] == [False, True]
    assert [group.sample_count for group in groups] == [1, 1]
    assert update["market_brief"].recommendations[0].salary_band.minimum == Decimal(
        "100000"
    )


def test_salary_recommendation_matches_requested_currency_and_period(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        *salary_group("usd-annual", "USD", "annual", 1, base=Decimal("80000")),
        *salary_group("usd-hourly", "USD", "hourly", 3, base=Decimal("40")),
        *salary_group("cad-annual", "CAD", "annual", 4, base=Decimal("90000")),
        *salary_group(
            "usd-annual-predicted",
            "USD",
            "annual",
            5,
            predicted=True,
            base=Decimal("100000"),
        ),
    ]
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Example City",
        country_code="IN",
        currency="usd",
        salary_period="annual",
    )

    update = market_analysis_node(
        sufficient_state(postings, validated_criteria=criteria)
    )
    band = update["market_brief"].recommendations[0].salary_band

    assert band.currency == "USD"
    assert band.period == "annual"
    assert band.minimum == Decimal("90000")
    assert band.maximum == Decimal("90000")
    assert any("matches the requested currency USD and period annual"
               in item for item in update["run_notes"].assumptions)


def test_salary_recommendation_does_not_substitute_unavailable_currency(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Example City",
        country_code="IN",
        currency="CAD",
    )

    update = market_analysis_node(
        sufficient_state(
            salary_group("usd", "USD", "annual", 2),
            validated_criteria=criteria,
        )
    )

    assert update["market_brief"].recommendations[0].salary_band is None
    assert any(
        "requested currency CAD" in item and "no other currency" in item
        for item in update["run_notes"].limitations
    )


def test_salary_recommendation_does_not_substitute_unavailable_period(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Example City",
        country_code="IN",
        currency="USD",
        salary_period="monthly",
    )

    update = market_analysis_node(
        sufficient_state(
            [
                *salary_group("annual", "USD", "annual", 2),
                *salary_group("hourly", "USD", "hourly", 3),
            ],
            validated_criteria=criteria,
        )
    )

    assert update["market_brief"].recommendations[0].salary_band is None
    assert any(
        "requested currency USD and period monthly" in item
        for item in update["run_notes"].limitations
    )


def test_salary_recommendation_uses_largest_group_without_preferences(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        *salary_group("usd", "USD", "annual", 2),
        *salary_group("cad", "CAD", "annual", 3),
    ]

    update = market_analysis_node(
        sufficient_state(
            postings,
            validated_criteria=JobSearchCriteria(
                role="Data Analyst",
                location="Example City",
                country_code="IN",
            ),
        )
    )
    band = update["market_brief"].recommendations[0].salary_band

    assert band.currency == "CAD"
    assert band.period == "annual"
    assert any("no requested currency or period" in item
               for item in update["run_notes"].assumptions)


def test_salary_recommendation_selects_period_within_requested_currency(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Example City",
        country_code="IN",
        currency="USD",
    )

    update = market_analysis_node(
        sufficient_state(
            [
                *salary_group("annual", "USD", "annual", 2),
                *salary_group("hourly", "USD", "hourly", 3),
                *salary_group("cad", "CAD", "annual", 5),
            ],
            validated_criteria=criteria,
        )
    )
    band = update["market_brief"].recommendations[0].salary_band

    assert band.currency == "USD"
    assert band.period == "hourly"
    assert any("requested currency USD" in item
               for item in update["run_notes"].assumptions)


def test_salary_recommendation_prefers_non_predicted_over_larger_predicted_group(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        *salary_group("actual", "USD", "annual", 1, predicted=False),
        *salary_group("estimated", "USD", "annual", 3, predicted=True),
    ]

    update = market_analysis_node(sufficient_state(postings))
    band = update["market_brief"].recommendations[0].salary_band

    assert band.minimum == Decimal("60000")
    assert band.currency == "USD"
    assert band.period == "annual"
    assert any("largest matching non-predicted distribution" in item
               for item in update["run_notes"].assumptions)


def test_salary_recommendation_is_unavailable_without_comparable_non_predicted_data(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting("undisclosed"),
        make_posting(
            "missing-period",
            salary_min=Decimal("70000"),
            salary_currency="USD",
        ),
    ]

    update = market_analysis_node(sufficient_state(postings))

    assert update["market_brief"].recommendations[0].salary_band is None
    assert any(
        "No comparable non-predicted salary distribution" in item
        for item in update["run_notes"].limitations
    )


def test_market_brief_json_and_markdown_derive_from_same_validated_brief(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    update = market_analysis_node(sufficient_state([make_posting()]))
    brief = update["market_brief"]

    assert json.loads(update["json_output"]) == json.loads(brief.model_dump_json())
    assert brief.summary in update["markdown_output"]
    assert brief.hiring_outlook.reason in update["markdown_output"]
    assert brief.insights[0].finding in update["markdown_output"]


def test_source_attribution_and_collection_date_are_in_brief_json_and_markdown(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    collection_date = date(2026, 12, 14)

    update = market_analysis_node(
        sufficient_state(
            [make_posting()],
            source_attribution=ADZUNA_SOURCE_ATTRIBUTION,
            collection_date=collection_date,
        )
    )

    brief = update["market_brief"]
    serialized = json.loads(update["json_output"])
    assert brief.source_attribution == ADZUNA_SOURCE_ATTRIBUTION
    assert brief.collection_date == collection_date
    assert serialized["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert serialized["collection_date"] == "2026-12-14"
    assert ADZUNA_SOURCE_ATTRIBUTION in update["markdown_output"]
    assert "Collection date: 2026-12-14" in update["markdown_output"]


def test_structured_llm_output_uses_market_brief_schema(monkeypatch):
    model = install_llm(monkeypatch, make_llm_brief())

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert model.schema is MarketBrief
    assert update["market_brief"].summary.startswith("The fetched sample")


def test_processing_state_is_analyzing_and_successful_update_completes(monkeypatch):
    observed_statuses = []

    def capture_processing_state(state, demand, compensation, skills):
        observed_statuses.append(state["workflow_status"])
        return make_llm_brief()

    monkeypatch.setattr(
        market_analysis,
        "_interpret_with_llm",
        capture_processing_state,
    )

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert observed_statuses == ["analyzing"]
    assert update["workflow_status"] == "completed"


def test_malformed_llm_structured_output_is_sanitized(monkeypatch):
    install_llm(monkeypatch, {"unexpected": "shape"})

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert update["workflow_status"] == "failed"
    assert update["error"]["code"] == "market_analysis_failed"
    assert update["error"]["message"] == "Market analysis could not be completed."
    assert "market_brief" not in update


def test_summary_outside_two_to_three_sentences_is_rejected(monkeypatch):
    install_llm(
        monkeypatch,
        make_llm_brief(summary="Only one sentence in this summary."),
    )

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert update["workflow_status"] == "failed"
    assert update["error"]["message"] == "Market analysis could not be completed."


def test_llm_invocation_failure_is_sanitized(monkeypatch):
    install_llm(
        monkeypatch,
        error=RuntimeError("OPENAI_API_KEY=secret https://internal.example"),
    )

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert update["workflow_status"] == "failed"
    assert "secret" not in str(update)
    assert "internal.example" not in str(update)


def test_unexpected_analysis_failure_is_sanitized(monkeypatch):
    install_llm(monkeypatch, make_llm_brief())
    monkeypatch.setattr(
        market_analysis,
        "calculate_demand_metrics",
        Mock(side_effect=RuntimeError("raw provider payload and secret")),
    )

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert update["workflow_status"] == "failed"
    assert "raw provider payload" not in str(update)
    assert "secret" not in str(update)


def test_small_sample_uses_qualified_conservative_outlook(monkeypatch):
    install_llm(
        monkeypatch,
        make_llm_brief(
            hiring_outlook=HiringOutlook(
                outlook="Favourable",
                reason="The candidate supply is abundant.",
            )
        ),
    )

    update = market_analysis_node(sufficient_state([make_posting()]))

    assert update["market_brief"].hiring_outlook.outlook == "Competitive"
    reason = update["market_brief"].hiring_outlook.reason
    assert "fewer than 50 postings" in reason
    assert "conservative classification" in reason
    assert "candidate supply" in reason
    assert "abundant" not in reason


def test_large_multi_employer_sample_can_support_high_demand_outlook(
    monkeypatch,
):
    install_llm(
        monkeypatch,
        make_llm_brief(
            hiring_outlook=HiringOutlook(
                outlook="Favourable",
                reason="The candidate supply is abundant.",
            )
        ),
    )
    postings = [
        make_posting(
            f"high-demand-{index}",
            company=f"Employer {index % 10}",
            description="Python required.",
        )
        for index in range(50)
    ]

    update = market_analysis_node(sufficient_state(postings))
    outlook = update["market_brief"].hiring_outlook

    assert outlook.outlook == "Hard to fill"
    assert "50 postings across 10 employers" in outlook.reason
    assert "Python in 50 of 50 descriptions" in outlook.reason
    assert "does not establish candidate scarcity" in outlook.reason
    assert "abundant" not in outlook.reason


def test_large_sample_with_limited_skill_evidence_stays_conservative(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(
            f"limited-evidence-{index}",
            company=f"Employer {index % 10}",
            description=None,
        )
        for index in range(60)
    ]

    update = market_analysis_node(sufficient_state(postings))
    outlook = update["market_brief"].hiring_outlook

    assert outlook.outlook == "Competitive"
    assert "60 postings across 10 employers" in outlook.reason
    assert "no skill appears in at least half" in outlook.reason
    assert "candidate supply" in outlook.reason


def test_missing_salary_is_disclosed_in_high_demand_outlook_reason(
    monkeypatch,
):
    install_llm(monkeypatch, make_llm_brief())
    postings = [
        make_posting(
            f"high-demand-no-salary-{index}",
            company=f"Employer {index % 10}",
            description="Python required.",
        )
        for index in range(50)
    ]

    update = market_analysis_node(sufficient_state(postings))
    outlook = update["market_brief"].hiring_outlook

    assert outlook.outlook == "Hard to fill"
    assert "Salary was disclosed in 0 of 50 postings." in outlook.reason
    assert "candidate scarcity" in outlook.reason
