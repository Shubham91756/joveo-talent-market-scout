import json
import sys
from datetime import date
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.state import (
    MAX_CLARIFICATION_QUESTIONS,
    MAX_POSTINGS_PER_ANALYSIS_BATCH,
    MAX_SEARCH_BROADENING_RETRIES,
    AgentState,
    SearchPlan,
)
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    CompensationAnalysis,
    HiringOutlook,
    JobSearchCriteria,
    MarketBrief,
    NormalizedJobPosting,
    RunNotes,
    SIMULATED_SOURCE_ATTRIBUTION,
    SkillsAnalysis,
)


def make_criteria():
    return JobSearchCriteria(
        role="Dummy Analyst",
        location="Example City",
        country_code="IN",
    )


def make_posting():
    return NormalizedJobPosting(
        job_id="adzuna:in:dummy-1",
        title="Dummy Analyst",
        company="Dummy Company",
        location="Example City",
    )


def run_collection_graph(updates):
    builder = StateGraph(AgentState)
    previous_node = START

    for index, (postings, warnings) in enumerate(updates):
        node_name = f"collect_{index}"

        def collect(_state, postings=postings, warnings=warnings):
            return {"postings": postings, "search_warnings": warnings}

        builder.add_node(node_name, collect)
        builder.add_edge(previous_node, node_name)
        previous_node = node_name

    builder.add_edge(previous_node, END)
    return builder.compile().invoke({})


def test_state_represents_an_initial_request():
    state: AgentState = {
        "original_user_request": "Dummy request for a market search.",
        "workflow_status": "initial",
        "data_status": "unknown",
    }

    assert state["original_user_request"].startswith("Dummy request")
    assert "validated_criteria" not in state


def test_state_represents_a_request_requiring_clarification():
    state: AgentState = {
        "original_user_request": "Dummy request with an unclear location.",
        "clarification_required": True,
        "clarification_questions": ["Which location should be searched?"],
        "clarification_complete": False,
        "workflow_status": "clarifying",
    }

    assert state["clarification_required"] is True
    assert len(state["clarification_questions"]) <= MAX_CLARIFICATION_QUESTIONS


def test_state_represents_clarification_answers():
    state: AgentState = {
        "clarification_questions": ["Which location should be searched?"],
        "clarification_answers": ["Example City"],
        "clarification_complete": True,
    }

    assert state["clarification_answers"] == ["Example City"]
    assert state["clarification_complete"] is True


def test_state_stores_a_validated_search_plan():
    search_plan = SearchPlan(
        title_variants=["Dummy Analyst", "Dummy Analytics Associate"],
        location="Example City",
        country_code="IN",
        date_from=date(2025, 1, 1),
        date_to=date(2025, 1, 31),
        target_postings=20,
    )
    state: AgentState = {
        "validated_criteria": make_criteria(),
        "search_plan": search_plan,
        "workflow_status": "planning",
    }

    assert state["validated_criteria"].country_code == "in"
    assert state["search_plan"].target_postings == 20
    assert state["search_plan"].location == "Example City"


def test_state_stores_postings_skipped_count_and_warnings():
    state: AgentState = {
        "postings": [make_posting()],
        "skipped_count": 1,
        "search_warnings": ["Dummy warning for state testing."],
    }

    assert state["postings"][0].job_id == "adzuna:in:dummy-1"
    assert state["skipped_count"] == 1
    assert len(state["search_warnings"]) == 1


def test_state_accepts_adzuna_attribution_with_collection_date():
    state: AgentState = {
        "source_attribution": ADZUNA_SOURCE_ATTRIBUTION,
        "collection_date": date(2026, 12, 14),
    }

    validated_state = TypeAdapter(AgentState).validate_python(state)

    assert validated_state["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert validated_state["collection_date"] == date(2026, 12, 14)


def test_state_accepts_simulated_attribution_without_collection_date():
    state: AgentState = {
        "source_attribution": SIMULATED_SOURCE_ATTRIBUTION,
        "collection_date": None,
    }

    validated_state = TypeAdapter(AgentState).validate_python(state)

    assert validated_state["source_attribution"] == SIMULATED_SOURCE_ATTRIBUTION
    assert validated_state["collection_date"] is None


def test_state_schema_declares_source_metadata_fields():
    properties = TypeAdapter(AgentState).json_schema()["properties"]

    assert properties["source_attribution"]["type"] == "string"
    assert properties["collection_date"]["anyOf"] == [
        {"format": "date", "type": "string"},
        {"type": "null"},
    ]


def test_graph_accumulates_postings_and_warnings_from_separate_updates():
    first_posting = make_posting()
    second_posting = NormalizedJobPosting(
        job_id="adzuna:in:dummy-2",
        title="Dummy Analyst",
        company="Another Dummy Company",
        location="Example City",
    )

    state = run_collection_graph(
        [
            ([first_posting], ["First dummy warning."]),
            ([second_posting], ["Second dummy warning."]),
        ]
    )

    assert [posting.job_id for posting in state["postings"]] == [
        first_posting.job_id,
        second_posting.job_id,
    ]
    assert state["search_warnings"] == [
        "First dummy warning.",
        "Second dummy warning.",
    ]


def test_graph_keeps_first_posting_for_duplicate_job_ids():
    first_posting = make_posting()
    duplicate_posting = NormalizedJobPosting(
        job_id=first_posting.job_id,
        title="Different Dummy Title",
        company="Different Dummy Company",
        location="Different Dummy Location",
    )
    second_posting = NormalizedJobPosting(
        job_id="adzuna:in:dummy-2",
        title="Another Dummy Analyst",
        company="Another Dummy Company",
        location="Example City",
    )

    state = run_collection_graph(
        [
            ([first_posting], []),
            ([duplicate_posting, second_posting], []),
        ]
    )

    assert state["postings"] == [first_posting, second_posting]


def test_graph_deduplicates_warnings_across_updates():
    state = run_collection_graph(
        [
            ([], ["Repeated dummy warning."]),
            ([], ["Repeated dummy warning.", "Another dummy warning."]),
        ]
    )

    assert state["search_warnings"] == [
        "Repeated dummy warning.",
        "Another dummy warning.",
    ]


def test_state_tracks_the_maximum_two_broadening_retries():
    state: AgentState = {
        "broadening_retries": MAX_SEARCH_BROADENING_RETRIES,
    }

    assert state["broadening_retries"] == 2
    assert MAX_SEARCH_BROADENING_RETRIES == 2


def test_state_represents_analysis_and_batches_over_200_postings():
    state: AgentState = {
        "demand_analysis": {
            "posting_count": 201,
            "title_counts": {},
            "location_counts": {},
        },
        "compensation_analysis": CompensationAnalysis(
            total_postings=201,
            salary_disclosed_postings=0,
            disclosure_rate_percent=0,
        ),
        "skills_analysis": SkillsAnalysis(description_posting_count=201),
        "analysis_batch": {
            "total_postings": 201,
            "batch_size": MAX_POSTINGS_PER_ANALYSIS_BATCH,
            "total_batches": 2,
            "completed_batches": [0],
            "current_batch": 1,
        },
    }

    assert state["demand_analysis"]["posting_count"] == 201
    assert state["compensation_analysis"].total_postings == 201
    assert state["skills_analysis"].description_posting_count == 201
    assert state["analysis_batch"]["batch_size"] == 200
    assert state["analysis_batch"]["total_batches"] == 2


def test_analysis_state_models_validate_and_serialize():
    state: AgentState = {
        "compensation_analysis": CompensationAnalysis(
            total_postings=2,
            salary_disclosed_postings=1,
            disclosure_rate_percent=50,
            limitations=["The salary period is unknown."],
        ),
        "skills_analysis": SkillsAnalysis(description_posting_count=2),
    }

    adapter = TypeAdapter(AgentState)
    validated_state = adapter.validate_python(state)
    serialized = json.loads(adapter.dump_json(validated_state))

    assert serialized["compensation_analysis"]["salary_disclosed_postings"] == 1
    assert serialized["compensation_analysis"]["disclosure_rate_percent"] == "50"
    assert serialized["skills_analysis"]["description_posting_count"] == 2


def test_state_represents_a_completed_market_brief():
    brief = MarketBrief(
        summary="Dummy summary for state testing.",
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason="Dummy reason for state testing.",
        ),
        run_notes=RunNotes(
            assumptions=["Dummy test assumption."],
        ),
    )
    state: AgentState = {
        "market_brief": brief,
        "json_output": brief.model_dump_json(),
        "markdown_output": "Dummy markdown output.",
        "workflow_status": "completed",
        "data_status": "sufficient",
    }

    assert state["market_brief"].hiring_outlook.outlook == "Competitive"
    assert state["json_output"].startswith("{")
    assert state["market_brief"].run_notes.assumptions == ["Dummy test assumption."]


def test_insufficient_data_does_not_fabricate_a_market_brief():
    state: AgentState = {
        "postings": [],
        "skipped_count": 2,
        "workflow_status": "completed",
        "data_status": "insufficient",
    }

    assert state["data_status"] == "insufficient"
    assert "market_brief" not in state


def test_state_accepts_partial_node_updates():
    current_state: AgentState = {
        "original_user_request": "Dummy request.",
        "workflow_status": "planning",
    }
    partial_update: AgentState = {
        "workflow_status": "searching",
        "broadening_retries": 0,
    }

    updated_state = {**current_state, **partial_update}

    assert updated_state["workflow_status"] == "searching"
    assert updated_state["original_user_request"] == "Dummy request."
