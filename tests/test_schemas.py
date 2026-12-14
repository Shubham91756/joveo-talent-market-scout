import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    CompensationAnalysis,
    HiringOutlook,
    JobSearchCriteria,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    NormalizedJobPosting,
    RunNotes,
    SIMULATED_SOURCE_ATTRIBUTION,
    SalaryBand,
    SalaryDistribution,
    SkillPrevalence,
    SkillsAnalysis,
)


def test_valid_job_search_criteria():
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Toronto",
        country_code="ca",
    )

    assert criteria.role == "Data Analyst"
    assert criteria.location == "Toronto"


def test_country_code_is_normalized_to_lowercase():
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="New Delhi",
        country_code="IN",
    )

    assert criteria.country_code == "in"


@pytest.mark.parametrize("country_code", ["IND", "1N", ""])
def test_invalid_country_code_format_is_rejected(country_code):
    with pytest.raises(ValidationError):
        JobSearchCriteria(
            role="Data Analyst",
            location="New Delhi",
            country_code=country_code,
        )


def test_currency_is_normalized_to_uppercase():
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Toronto",
        country_code="ca",
        currency="cad",
    )

    assert criteria.currency == "CAD"


def test_job_search_criteria_accepts_optional_salary_period():
    criteria = JobSearchCriteria(
        role="Data Analyst",
        location="Toronto",
        country_code="ca",
        salary_period="annual",
    )

    assert criteria.salary_period == "annual"


def test_job_posting_allows_missing_salary_information():
    posting = NormalizedJobPosting(
        job_id="dummy-job-1",
        title="Dummy Analyst",
        company="Example Company",
        location="Toronto",
    )

    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_currency is None
    assert posting.salary_period is None
    assert posting.salary_is_predicted is None


@pytest.mark.parametrize("salary_is_predicted", [True, False, None])
def test_salary_prediction_status(salary_is_predicted):
    posting = NormalizedJobPosting(
        job_id="dummy-job-3",
        title="Dummy Analyst",
        company="Example Company",
        location="Toronto",
        salary_is_predicted=salary_is_predicted,
    )

    assert posting.salary_is_predicted is salary_is_predicted


def test_job_posting_rejects_invalid_salary_range():
    with pytest.raises(ValidationError):
        NormalizedJobPosting(
            job_id="dummy-job-2",
            title="Dummy Analyst",
            company="Example Company",
            location="Toronto",
            salary_min=Decimal("100"),
            salary_max=Decimal("50"),
        )


@pytest.mark.parametrize(
    "values",
    [
        {"minimum": Decimal("80000"), "maximum": Decimal("100000")},
        {"minimum": Decimal("80000")},
        {"maximum": Decimal("100000")},
    ],
)
def test_salary_band_accepts_one_or_both_bounds(values):
    salary_band = SalaryBand(**values)

    assert salary_band.minimum == values.get("minimum")
    assert salary_band.maximum == values.get("maximum")


@pytest.mark.parametrize("field", ["minimum", "maximum"])
def test_salary_band_rejects_boolean_bounds(field):
    with pytest.raises(ValidationError):
        SalaryBand(**{field: True, "minimum" if field == "maximum" else "maximum": 100})


@pytest.mark.parametrize(
    "salary_value",
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
@pytest.mark.parametrize("field", ["minimum", "maximum"])
def test_salary_band_rejects_non_finite_bounds(field, salary_value):
    with pytest.raises(ValidationError):
        SalaryBand(**{field: salary_value})


def test_salary_band_retains_non_negative_and_order_constraints():
    with pytest.raises(ValidationError):
        SalaryBand(minimum=Decimal("-1"))
    with pytest.raises(ValidationError):
        SalaryBand(minimum=Decimal("100"), maximum=Decimal("99"))


def test_market_insight_rejects_invalid_confidence_level():
    with pytest.raises(ValidationError):
        MarketInsight(
            finding="Dummy test finding.",
            confidence_level="certain",
            supporting_posting_count=0,
        )


@pytest.mark.parametrize(
    ("supporting_posting_count", "confidence_level"),
    [
        (1, "low"),
        (14, "low"),
        (15, "medium"),
        (49, "medium"),
        (50, "high"),
    ],
)
def test_market_insight_confidence_matches_supporting_count(
    supporting_posting_count,
    confidence_level,
):
    insight = MarketInsight(
        finding="Dummy test finding.",
        confidence_level=confidence_level,
        supporting_posting_count=supporting_posting_count,
    )

    assert insight.supporting_posting_count == supporting_posting_count


@pytest.mark.parametrize(
    ("supporting_posting_count", "confidence_level"),
    [(0, "low"), (14, "medium"), (15, "low"), (50, "medium"), (True, "low")],
)
def test_market_insight_rejects_zero_or_inconsistent_support(
    supporting_posting_count,
    confidence_level,
):
    with pytest.raises(ValidationError):
        MarketInsight(
            finding="Dummy test finding.",
            confidence_level=confidence_level,
            supporting_posting_count=supporting_posting_count,
        )


def test_hiring_outlook_rejects_invalid_value():
    with pytest.raises(ValidationError):
        HiringOutlook(outlook="Unknown", reason="Dummy test reason.")


def make_salary_distribution(**overrides):
    values = {
        "currency": "usd",
        "period": "annual",
        "salary_is_predicted": False,
        "sample_count": 2,
        "median": Decimal("100000"),
        "p25": Decimal("80000"),
        "p75": Decimal("120000"),
    }
    values.update(overrides)
    return SalaryDistribution(**values)


def test_valid_compensation_and_skills_analysis():
    compensation = CompensationAnalysis(
        total_postings=4,
        salary_disclosed_postings=2,
        disclosure_rate_percent=Decimal("50.00"),
        salary_distributions=[make_salary_distribution()],
    )
    skills = SkillsAnalysis(
        description_posting_count=4,
        skills=[
            SkillPrevalence(
                skill="Python",
                posting_count=2,
                prevalence_percent=Decimal("50.00"),
            )
        ],
    )

    assert compensation.salary_distributions[0].currency == "USD"
    assert skills.skills[0].posting_count == 2
    assert skills.skills[0].prevalence_percent == Decimal("50.00")


def test_disclosed_salary_may_have_no_comparable_distribution():
    compensation = CompensationAnalysis(
        total_postings=4,
        salary_disclosed_postings=1,
        disclosure_rate_percent=Decimal("25.00"),
        salary_distributions=[],
        limitations=["Salary currency and period were not supplied."],
    )

    assert compensation.salary_disclosed_postings == 1
    assert compensation.salary_distributions == []


@pytest.mark.parametrize(
    ("total_postings", "salary_disclosed_postings", "percentage"),
    [
        (3, 0, Decimal("0")),
        (10000, 1234, Decimal("12.34")),
        (10000, 1234, Decimal("12.340")),
        (1, 1, Decimal("100")),
    ],
)
def test_valid_percentages_use_at_most_two_meaningful_decimal_places(
    total_postings,
    salary_disclosed_postings,
    percentage,
):
    compensation = CompensationAnalysis(
        total_postings=total_postings,
        salary_disclosed_postings=salary_disclosed_postings,
        disclosure_rate_percent=percentage,
    )
    skill = SkillPrevalence(
        skill="Python",
        posting_count=salary_disclosed_postings,
        prevalence_percent=percentage,
    )

    assert compensation.disclosure_rate_percent == percentage
    assert skill.prevalence_percent == percentage


@pytest.mark.parametrize(
    "percentage",
    [
        Decimal("12.345"),
        Decimal("-0.01"),
        Decimal("100.01"),
        True,
        False,
    ],
)
def test_disclosure_rate_rejects_excess_precision_invalid_bounds_and_booleans(
    percentage,
):
    with pytest.raises(ValidationError):
        CompensationAnalysis(
            total_postings=100000,
            salary_disclosed_postings=12345,
            disclosure_rate_percent=percentage,
        )


@pytest.mark.parametrize(
    "percentage",
    [
        Decimal("12.345"),
        Decimal("-0.01"),
        Decimal("100.01"),
        True,
        False,
    ],
)
def test_skill_prevalence_rejects_excess_precision_invalid_bounds_and_booleans(
    percentage,
):
    with pytest.raises(ValidationError):
        SkillPrevalence(
            skill="Python",
            posting_count=1,
            prevalence_percent=percentage,
        )


def test_zero_salary_disclosure_rate_is_valid():
    compensation = CompensationAnalysis(
        total_postings=3,
        salary_disclosed_postings=0,
        disclosure_rate_percent=Decimal("0"),
        salary_distributions=[],
    )

    assert compensation.disclosure_rate_percent == Decimal("0")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_postings", -1),
        ("total_postings", True),
        ("salary_disclosed_postings", -1),
        ("salary_disclosed_postings", True),
    ],
)
def test_compensation_analysis_rejects_invalid_counts(field, value):
    values = {
        "total_postings": 1,
        "salary_disclosed_postings": 0,
        "disclosure_rate_percent": Decimal("0"),
    }
    values[field] = value
    with pytest.raises(ValidationError):
        CompensationAnalysis(**values)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_count", 0),
        ("sample_count", -1),
        ("sample_count", True),
    ],
)
def test_salary_distribution_rejects_invalid_sample_counts(field, value):
    with pytest.raises(ValidationError):
        make_salary_distribution(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("description_posting_count", -1),
        ("description_posting_count", True),
    ],
)
def test_skills_analysis_rejects_invalid_description_counts(field, value):
    with pytest.raises(ValidationError):
        SkillsAnalysis(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("posting_count", -1),
        ("posting_count", True),
    ],
)
def test_skill_prevalence_rejects_invalid_posting_counts(field, value):
    with pytest.raises(ValidationError):
        SkillPrevalence(
            skill="Python",
            posting_count=value,
            prevalence_percent=Decimal("0"),
        )


@pytest.mark.parametrize(
    ("p25", "median", "p75"),
    [
        (Decimal("101"), Decimal("100"), Decimal("120")),
        (Decimal("80"), Decimal("79"), Decimal("120")),
        (Decimal("80"), Decimal("100"), Decimal("99")),
    ],
)
def test_salary_distribution_rejects_invalid_percentile_order(p25, median, p75):
    with pytest.raises(ValidationError):
        make_salary_distribution(p25=p25, median=median, p75=p75)


@pytest.mark.parametrize("field", ["currency", "period"])
def test_salary_distribution_requires_currency_and_period(field):
    with pytest.raises(ValidationError):
        make_salary_distribution(**{field: None})


@pytest.mark.parametrize(
    "salary_value",
    [Decimal("-1"), Decimal("NaN"), Decimal("Infinity")],
)
def test_salary_distribution_rejects_negative_or_non_finite_values(salary_value):
    with pytest.raises(ValidationError):
        make_salary_distribution(median=salary_value)


def test_predicted_and_non_predicted_salary_groups_remain_separate():
    compensation = CompensationAnalysis(
        total_postings=2,
        salary_disclosed_postings=2,
        disclosure_rate_percent=Decimal("100"),
        salary_distributions=[
            make_salary_distribution(sample_count=1, salary_is_predicted=True),
            make_salary_distribution(sample_count=1, salary_is_predicted=False),
        ],
    )

    assert [
        distribution.salary_is_predicted
        for distribution in compensation.salary_distributions
    ] == [True, False]


def test_compensation_analysis_rejects_inconsistent_counts_or_duplicate_groups():
    with pytest.raises(ValidationError):
        CompensationAnalysis(
            total_postings=1,
            salary_disclosed_postings=2,
            disclosure_rate_percent=Decimal("200"),
        )

    distribution = make_salary_distribution()
    with pytest.raises(ValidationError):
        CompensationAnalysis(
            total_postings=2,
            salary_disclosed_postings=2,
            disclosure_rate_percent=Decimal("100"),
            salary_distributions=[distribution, distribution],
        )


def test_skills_analysis_checks_prevalence_and_description_denominator():
    with pytest.raises(ValidationError):
        SkillsAnalysis(
            description_posting_count=2,
            skills=[
                SkillPrevalence(
                    skill="Python",
                    posting_count=1,
                    prevalence_percent=Decimal("40"),
                )
            ],
        )

    with pytest.raises(ValidationError):
        SkillsAnalysis(
            description_posting_count=0,
            skills=[
                SkillPrevalence(
                    skill="Python",
                    posting_count=1,
                    prevalence_percent=Decimal("100"),
                )
            ],
        )


def test_market_brief_accepts_structured_run_notes():
    brief = MarketBrief(
        summary="Dummy summary for schema validation.",
        insights=[],
        recommendations=[
            MarketRecommendations(
                suggested_job_title="Dummy Analyst",
                salary_band=None,
                priority_skills=["Dummy skill"],
            )
        ],
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason="Dummy reason for schema validation.",
        ),
        run_notes=RunNotes(
            questions_asked=["Dummy test question?"],
            answers_received=["Dummy test answer."],
            postings_analysed=0,
            assumptions=["Dummy test assumption."],
            limitations=["Dummy test limitation."],
        ),
    )

    assert brief.run_notes.postings_analysed == 0
    assert brief.run_notes.questions_asked == ["Dummy test question?"]
    assert brief.compensation_analysis is None
    assert brief.skills_analysis is None


def test_market_brief_serializes_to_json():
    brief = MarketBrief(
        summary="Dummy summary for JSON validation.",
        hiring_outlook=HiringOutlook(
            outlook="Favourable",
            reason="Dummy reason for JSON validation.",
        ),
        run_notes=RunNotes(postings_analysed=0),
        compensation_analysis=CompensationAnalysis(
            total_postings=2,
            salary_disclosed_postings=1,
            disclosure_rate_percent=Decimal("50"),
            salary_distributions=[],
        ),
        skills_analysis=SkillsAnalysis(
            description_posting_count=2,
            skills=[
                SkillPrevalence(
                    skill="SQL",
                    posting_count=1,
                    prevalence_percent=Decimal("50"),
                )
            ],
        ),
    )

    serialized = json.loads(brief.model_dump_json())

    assert serialized["summary"] == "Dummy summary for JSON validation."
    assert serialized["run_notes"]["postings_analysed"] == 0
    assert serialized["hiring_outlook"]["outlook"] == "Favourable"
    assert serialized["compensation_analysis"]["disclosure_rate_percent"] == "50"
    assert serialized["skills_analysis"]["skills"][0]["skill"] == "SQL"


def test_market_brief_serializes_source_attribution_and_collection_date():
    brief = MarketBrief(
        summary="Dummy summary for source metadata validation.",
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason="Dummy reason for source metadata validation.",
        ),
        source_attribution=ADZUNA_SOURCE_ATTRIBUTION,
        collection_date=date(2026, 12, 14),
    )

    serialized = json.loads(brief.model_dump_json())

    assert serialized["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert serialized["collection_date"] == "2026-12-14"


def test_market_brief_requires_date_for_adzuna_attribution():
    with pytest.raises(ValidationError, match="requires a collection date"):
        MarketBrief(
            summary="Dummy summary for missing collection date.",
            hiring_outlook=HiringOutlook(
                outlook="Competitive",
                reason="Dummy reason for missing collection date.",
            ),
            source_attribution=ADZUNA_SOURCE_ATTRIBUTION,
        )


def test_simulated_brief_cannot_claim_an_adzuna_collection_date():
    with pytest.raises(ValidationError, match="simulated data"):
        MarketBrief(
            summary="Dummy summary for simulated source validation.",
            hiring_outlook=HiringOutlook(
                outlook="Competitive",
                reason="Dummy reason for simulated source validation.",
            ),
            source_attribution=SIMULATED_SOURCE_ATTRIBUTION,
            collection_date=date(2026, 12, 14),
        )


def test_package_level_imports():
    from schemas import MarketBrief as ExportedMarketBrief
    from schemas import NormalizedJobPosting as ExportedNormalizedJobPosting

    assert ExportedMarketBrief is MarketBrief
    assert ExportedNormalizedJobPosting is NormalizedJobPosting
