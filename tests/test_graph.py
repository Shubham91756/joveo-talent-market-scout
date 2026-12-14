import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.types import Command

import agent.graph as graph_module
import agent.job_search as job_search_node_module
import agent.market_analysis as market_analysis_module
import agent.search_planning as search_planning
from agent.graph import create_graph
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    ConstraintOrigin,
    HiringOutlook,
    MarketBrief,
    MarketRecommendations,
    NormalizedJobPosting,
    RunNotes,
    SearchPlan,
    SearchPlanProvenance,
)


@pytest.fixture(autouse=True)
def mock_title_expansion(monkeypatch):
    monkeypatch.setenv("ADZUNA_LIVE_SEARCH_ENABLED", "false")
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role], None),
    )
    class FakeBoundSearchModel:
        def invoke(self, messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content="Search results received.")
            plan = SearchPlan.model_validate_json(messages[-1].content)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": plan.model_dump(mode="json"),
                        "id": f"graph-search-call-{plan.target_postings}",
                    }
                ]
            )

    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: FakeBoundSearchModel(),
    )


def make_posting(index):
    return NormalizedJobPosting(
        job_id=f"dummy-job-{index}",
        title="Data Analyst",
        company="Example Employer",
        location="Example City",
        description="Python and SQL experience.",
        posting_date=date(2026, 12, 1),
    )


def search_result(postings, *, status="success", target_reached=None):
    if target_reached is None:
        target_reached = len(postings) == 100
    result = {
        "status": status,
        "postings": [posting.model_dump(mode="json") for posting in postings],
        "postings_count": len(postings),
        "skipped_count": 0,
        "warnings": [],
        "searches_performed": 1 if status == "success" else 0,
        "target_postings": 100,
        "target_reached": target_reached,
    }
    if status == "success":
        result.update({
            "source_attribution": ADZUNA_SOURCE_ATTRIBUTION,
            "collection_date": "2026-12-14",
        })
    return result


def install_llm(monkeypatch, error=None):
    brief = MarketBrief(
        summary=(
            "The fetched sample contains dated job postings. "
            "Compensation and skill evidence are limited to those postings."
        ),
        recommendations=[
            MarketRecommendations(
                suggested_job_title="Data Analyst",
                priority_skills=["Python", "SQL"],
            )
        ],
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason=(
                "The sample contains one observed job title and employer, but "
                "postings alone cannot establish candidate supply, application "
                "volume, or time-to-fill."
            ),
        ),
        run_notes=RunNotes(),
    )
    structured_model = Mock()
    if error is None:
        structured_model.invoke.return_value = brief
    else:
        structured_model.invoke.side_effect = error
    chat_model = Mock()
    chat_model.with_structured_output.return_value = structured_model
    monkeypatch.setattr(
        market_analysis_module,
        "get_chat_model",
        Mock(return_value=chat_model),
    )
    return structured_model


def install_search_tool(monkeypatch, invoke):
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )


def test_clear_request_reaches_planning_without_interruption():
    graph = create_graph()
    config = {"configurable": {"thread_id": "clear-request-thread"}}

    updates = list(
        graph.stream(
            {
                "original_user_request": (
                    "Find data analyst jobs in Toronto, Canada."
                ),
            },
            config=config,
            stream_mode="updates",
        )
    )

    assert any("planning" in update for update in updates)
    assert not any("clarification" in update for update in updates)
    final_state = graph.get_state(config).values
    assert final_state["workflow_status"] == "search_planned"
    assert final_state["search_status"] == "disabled"
    assert final_state["searches_performed"] == 0
    assert final_state["validated_criteria"].role == "data analyst"
    assert final_state["search_plan"].target_postings == 100
    assert "__interrupt__" not in final_state


def test_assessment_clear_request_reaches_planning_without_clarification():
    graph = create_graph()
    config = {"configurable": {"thread_id": "assessment-clear-bangalore"}}

    state = graph.invoke(
        {"original_user_request": "Data Analyst, Bangalore"},
        config=config,
    )

    assert "__interrupt__" not in state
    assert state["validated_criteria"].role == "Data Analyst"
    assert state["validated_criteria"].location == "Bangalore"
    assert state["validated_criteria"].country_code == "in"
    assert state["workflow_status"] == "search_planned"
    assert state["search_plan"].location == "Bangalore"


def test_ambiguous_request_pauses_at_clarification():
    graph = create_graph()
    config = {"configurable": {"thread_id": "ambiguous-request-thread"}}

    paused = graph.invoke(
        {"original_user_request": "Find jobs in Toronto, Canada."},
        config=config,
    )

    assert "__interrupt__" in paused
    assert paused["clarification_required"] is True
    assert paused["workflow_status"] == "clarifying"
    assert paused["__interrupt__"][0].value["questions"] == [
        "What job role or role category should I search for?"
    ]


def test_assessment_engineer_texas_pauses_and_resumes_to_planning():
    graph = create_graph()
    config = {"configurable": {"thread_id": "assessment-engineer-texas"}}

    paused = graph.invoke(
        {"original_user_request": "Engineer, Texas"},
        config=config,
    )

    questions = paused["__interrupt__"][0].value["questions"]
    assert len(questions) == 2
    assert "engineering specialty" in questions[0].casefold()
    assert "specific city" in questions[1].casefold()
    assert paused["validated_criteria"].role == "Engineer"
    assert paused["validated_criteria"].location == "Texas"

    resumed = graph.invoke(
        Command(resume={"answers": ["Software", "Statewide"]}),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert resumed["clarification_complete"] is True
    assert resumed["validated_criteria"].role == "Software engineer"
    assert resumed["validated_criteria"].location == "Texas"
    assert resumed["validated_criteria"].country_code == "us"
    assert resumed["workflow_status"] == "search_planned"
    assert resumed["search_plan"].title_variants[0] == "Software engineer"
    assert resumed["search_plan"].location == "Texas"


def test_resuming_same_thread_resolves_criteria_and_reaches_planning():
    graph = create_graph()
    config = {"configurable": {"thread_id": "resume-request-thread"}}
    graph.invoke(
        {"original_user_request": "Find jobs in Toronto, Canada."},
        config=config,
    )

    resumed = graph.invoke(
        Command(resume={"answers": ["Data analyst"]}),
        config=config,
    )

    assert resumed["clarification_complete"] is True
    assert resumed["clarification_answers"] == ["Data analyst"]
    assert resumed["workflow_status"] == "search_planned"
    assert resumed["search_status"] == "disabled"
    assert resumed["searches_performed"] == 0
    assert resumed["validated_criteria"].role == "Data analyst"
    assert resumed["validated_criteria"].location == "Toronto, Canada"
    assert resumed["validated_criteria"].country_code == "ca"
    assert resumed["search_plan"].title_variants[0] == "Data analyst"
    assert resumed["search_plan"].location == "Toronto, Canada"
    assert "__interrupt__" not in resumed


def test_failed_criteria_resolution_does_not_reach_planning():
    graph = create_graph()
    config = {"configurable": {"thread_id": "failed-resolution-thread"}}
    graph.invoke(
        {"original_user_request": "Find data analyst jobs in Toronto."},
        config=config,
    )

    updates = list(
        graph.stream(
            Command(resume={"answers": ["Atlantis"]}),
            config=config,
            stream_mode="updates",
        )
    )
    final_state = graph.get_state(config).values

    assert any("criteria_resolution" in update for update in updates)
    assert not any("planning" in update for update in updates)
    assert final_state["workflow_status"] == "failed"
    assert final_state["error"]["code"] == "unusable_country_answer"


def test_invalid_intake_ends_without_interrupting_or_planning():
    graph = create_graph()
    config = {"configurable": {"thread_id": "invalid-intake-thread"}}

    updates = list(
        graph.stream(
            {"original_user_request": "   "},
            config=config,
            stream_mode="updates",
        )
    )
    final_state = graph.get_state(config).values

    assert any("intake" in update for update in updates)
    assert not any("clarification" in update for update in updates)
    assert not any("planning" in update for update in updates)
    assert final_state["workflow_status"] == "failed"
    assert final_state["error"]["code"] == "invalid_request"


def test_failed_clarification_ends_without_proceeding_to_planning():
    graph = create_graph()
    config = {"configurable": {"thread_id": "failed-clarification-thread"}}

    updates = list(
        graph.stream(
            {
                "original_user_request": "Find jobs in Toronto, Canada.",
                "clarification_answers": None,
            },
            config=config,
            stream_mode="updates",
        )
    )
    final_state = graph.get_state(config).values

    assert any("clarification" in update for update in updates)
    assert not any("planning" in update for update in updates)
    assert final_state["workflow_status"] == "failed"
    assert final_state["error"]["code"] == "invalid_clarification_answers"


def test_clear_request_reaches_market_analysis(monkeypatch):
    structured_model = install_llm(monkeypatch)
    postings = [make_posting(index) for index in range(100)]
    invoke = Mock(return_value=search_result(postings, target_reached=True))
    install_search_tool(monkeypatch, invoke)
    graph = create_graph()

    state = graph.invoke(
        {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
        config={"configurable": {"thread_id": "clear-request-market-analysis"}},
    )

    assert invoke.call_count == 1
    structured_model.invoke.assert_called_once()
    assert state["workflow_status"] == "completed"
    assert state["search_status"] == "completed"
    assert state["data_status"] == "sufficient"
    assert state["search_attempts"] == 1
    assert state["broadening_retries"] == 0
    assert state["demand_analysis"]["posting_count"] == 100
    assert state["compensation_analysis"].total_postings == 100
    assert state["skills_analysis"].description_posting_count == 100
    assert state["market_brief"].run_notes.postings_analysed == 100
    assert state["market_brief"].source_attribution == ADZUNA_SOURCE_ATTRIBUTION
    assert state["market_brief"].collection_date == date(2026, 12, 14)
    assert json.loads(state["json_output"])["collection_date"] == "2026-12-14"
    assert ADZUNA_SOURCE_ATTRIBUTION in state["markdown_output"]
    assert "Collection date: 2026-12-14" in state["markdown_output"]
    assert json.loads(state["json_output"]) == json.loads(
        state["market_brief"].model_dump_json()
    )
    assert state["market_brief"].summary in state["markdown_output"]
    assert state["run_notes"] == state["market_brief"].run_notes


def test_ambiguous_request_pauses_and_resumes_before_market_analysis(monkeypatch):
    structured_model = install_llm(monkeypatch)
    postings = [make_posting(index) for index in range(100)]
    invoke = Mock(return_value=search_result(postings, target_reached=True))
    install_search_tool(monkeypatch, invoke)
    graph = create_graph()
    config = {"configurable": {"thread_id": "ambiguous-market-analysis"}}

    paused = graph.invoke(
        {"original_user_request": "Find jobs in Toronto, Canada."},
        config=config,
    )

    assert "__interrupt__" in paused
    assert structured_model.invoke.call_count == 0
    assert invoke.call_count == 0

    resumed = graph.invoke(
        Command(resume={"answers": ["Data analyst"]}),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert resumed["clarification_complete"] is True
    assert resumed["clarification_answers"] == ["Data analyst"]
    assert invoke.call_count == 1
    assert structured_model.invoke.call_count == 1
    assert resumed["workflow_status"] == "completed"
    assert "market_brief" in resumed


def test_underfilled_successful_search_reaches_analysis_with_limitation(
    monkeypatch,
):
    structured_model = install_llm(monkeypatch)
    invoke = Mock(
        side_effect=[
            search_result([make_posting(1)], target_reached=False),
            search_result([make_posting(2)], target_reached=False),
            search_result([make_posting(3)], target_reached=False),
        ]
    )
    install_search_tool(monkeypatch, invoke)
    graph = create_graph()
    config = {
        "configurable": {"thread_id": "underfilled-market-analysis"}
    }

    updates = list(
        graph.stream(
            {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
            config=config,
            stream_mode="updates",
        )
    )
    state = graph.get_state(config).values

    assert invoke.call_count == 2
    assert structured_model.invoke.call_count == 1
    assert sum("job_search" in update for update in updates) == 2
    assert sum("broaden_search" in update for update in updates) == 1
    assert any("finalize_search" in update for update in updates)
    assert any("market_analysis" in update for update in updates)
    assert state["search_status"] == "completed"
    assert state["data_status"] == "sufficient"
    assert state["target_reached"] is False
    assert state["workflow_status"] == "completed"
    assert 1 <= state["demand_analysis"]["posting_count"] <= 3
    assert state["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert state["collection_date"] == date(2026, 12, 14)
    assert any(
        "incomplete" in limitation.casefold()
        for limitation in state["run_notes"].limitations
    )


def test_maximum_two_graph_retries_then_analyzes_partial_results(monkeypatch):
    structured_model = install_llm(monkeypatch)
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Toronto, Canada",
        country_code="ca",
        date_from=date(2026, 11, 14),
        date_to=date(2026, 12, 14),
        target_postings=100,
        search_terms=["optional term"],
        provenance=SearchPlanProvenance(
            title_variants=[ConstraintOrigin.USER_EXPLICIT],
            location=ConstraintOrigin.USER_EXPLICIT,
            country_code=ConstraintOrigin.DERIVED,
            date_from=ConstraintOrigin.PLANNER_DEFAULT,
            date_to=ConstraintOrigin.PLANNER_DEFAULT,
            target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            search_terms=[ConstraintOrigin.PLANNER_SUGGESTION],
        ),
    )
    monkeypatch.setattr(
        graph_module,
        "search_planning_node",
        lambda state: {"search_plan": plan},
    )
    invoke = Mock(
        side_effect=[
            search_result([make_posting(1)], target_reached=False),
            search_result([make_posting(2)], target_reached=False),
            search_result([make_posting(3)], target_reached=False),
        ]
    )
    install_search_tool(monkeypatch, invoke)
    graph = create_graph()
    config = {"configurable": {"thread_id": "maximum-retries-partial-analysis"}}

    updates = list(
        graph.stream(
            {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
            config=config,
            stream_mode="updates",
        )
    )
    state = graph.get_state(config).values

    assert invoke.call_count == 3
    assert sum("job_search" in update for update in updates) == 3
    assert sum("broaden_search" in update for update in updates) == 2
    assert structured_model.invoke.call_count == 1
    assert state["search_attempts"] == 3
    assert state["broadening_retries"] == 2
    assert state["demand_analysis"]["posting_count"] == 3
    assert state["workflow_status"] == "completed"
    assert any(
        "Maximum search-broadening retries (2) reached." in warning
        for warning in state["search_warnings"]
    )
    assert any(
        "incomplete" in limitation.casefold()
        for limitation in state["market_brief"].run_notes.limitations
    )


def test_zero_postings_end_without_fabricating_market_brief(monkeypatch):
    invoke = Mock(return_value=search_result([], target_reached=False))
    install_search_tool(monkeypatch, invoke)
    analysis_node = Mock(side_effect=AssertionError("analysis must not run"))
    monkeypatch.setattr(graph_module, "market_analysis_node", analysis_node)

    state = create_graph().invoke(
        {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
        config={"configurable": {"thread_id": "zero-market-analysis"}},
    )

    assert state["search_status"] == "completed"
    assert state["data_status"] == "insufficient"
    assert state["postings"] == []
    assert state["workflow_status"] == "completed"
    assert not any(
        key in state for key in ("market_brief", "json_output", "markdown_output")
    )
    analysis_node.assert_not_called()


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("disabled", None),
        ("failed", RuntimeError("API key=do-not-expose")),
    ],
)
def test_disabled_and_failed_searches_do_not_invoke_analysis(
    monkeypatch,
    status,
    error,
):
    if status == "disabled":
        invoke = Mock(
            return_value=search_result([], status="disabled", target_reached=False)
        )
    else:
        invoke = Mock(side_effect=error)
    install_search_tool(monkeypatch, invoke)
    analysis_node = Mock(side_effect=AssertionError("analysis must not run"))
    monkeypatch.setattr(graph_module, "market_analysis_node", analysis_node)

    state = create_graph().invoke(
        {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
        config={"configurable": {"thread_id": f"{status}-market-analysis"}},
    )

    assert state["search_status"] == status
    assert state["workflow_status"] in {"search_planned", "failed"}
    assert not any(
        key in state for key in ("market_brief", "json_output", "markdown_output")
    )
    analysis_node.assert_not_called()


def test_analysis_failure_returns_sanitized_failed_graph_state(monkeypatch):
    structured_model = install_llm(
        monkeypatch,
        error=RuntimeError(
            "OPENAI_API_KEY=secret-value https://private.example/request"
        ),
    )
    postings = [make_posting(index) for index in range(100)]
    invoke = Mock(return_value=search_result(postings, target_reached=True))
    install_search_tool(monkeypatch, invoke)

    state = create_graph().invoke(
        {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
        config={"configurable": {"thread_id": "sanitized-market-analysis-failure"}},
    )

    structured_model.invoke.assert_called_once()
    assert state["workflow_status"] == "failed"
    assert state["search_status"] == "completed"
    assert state["error"]["code"] == "market_analysis_failed"
    assert state["error"]["message"] == "Market analysis could not be completed."
    assert "secret-value" not in str(state)
    assert "private.example" not in str(state)
    assert not any(
        key in state for key in ("market_brief", "json_output", "markdown_output")
    )
