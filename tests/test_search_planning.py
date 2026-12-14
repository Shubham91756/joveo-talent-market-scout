import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.types import Command

import agent.graph as graph_module
import agent.job_search as job_search_node_module
import agent.search_planning as search_planning
from agent.graph import create_graph
from agent.search_planning import search_planning_node
from agent.state import AgentState
from schemas import JobSearchCriteria, MAX_TARGET_POSTINGS, SearchPlan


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
                        "id": "planning-test-search-call",
                    }
                ],
            )

    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: FakeBoundSearchModel(),
    )


def criteria(**overrides):
    values = {
        "role": "Data analyst",
        "location": "Toronto, Canada",
        "country_code": "ca",
        "search_terms": ["SQL", "Python"],
    }
    values.update(overrides)
    return JobSearchCriteria.model_validate(values)


def test_clear_validated_criteria_produce_a_valid_search_plan(monkeypatch):
    monkeypatch.setattr(search_planning, "_current_date", lambda: date(2026, 12, 13))

    result = search_planning_node({"validated_criteria": criteria()})

    plan = result["search_plan"]
    assert isinstance(plan, SearchPlan)
    assert result["workflow_status"] == "search_planned"
    assert plan.target_postings == 100
    assert plan.date_from == date(2026, 11, 13)
    assert plan.date_to == date(2026, 12, 13)


def test_original_role_is_always_preserved():
    result = search_planning_node(
        {"validated_criteria": criteria(role="Unmapped specialist")}
    )

    assert result["search_plan"].title_variants[0] == "Unmapped specialist"


def test_planner_uses_title_variants_from_expansion(monkeypatch):
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role, "Business Data Analyst"], None),
    )

    result = search_planning_node(
        {"validated_criteria": criteria(role="Data analyst")}
    )

    assert result["search_plan"].title_variants == [
        "Data analyst",
        "Business Data Analyst",
    ]


def test_exact_location_country_and_search_terms_are_preserved():
    search_criteria = criteria(
        role="Software Engineer",
        location="  Bengaluru, Karnataka, India  ",
        country_code="IN",
        search_terms=["distributed systems", "Go"],
    )
    result = search_planning_node({"validated_criteria": search_criteria})

    plan = result["search_plan"]
    assert plan.location == search_criteria.location
    assert plan.country_code == search_criteria.country_code
    assert plan.search_terms == ["distributed systems", "Go"]


def test_default_target_is_capped_by_the_search_volume_limit(monkeypatch):
    monkeypatch.setattr(
        search_planning,
        "DEFAULT_TARGET_POSTINGS",
        MAX_TARGET_POSTINGS + 1,
    )

    result = search_planning_node({"validated_criteria": criteria()})

    assert result["search_plan"].target_postings == MAX_TARGET_POSTINGS


@pytest.mark.parametrize(
    ("state", "error_code"),
    [
        ({}, "missing_validated_criteria"),
        (
            {"validated_criteria": {"role": "Data analyst"}},
            "invalid_validated_criteria",
        ),
        (
            {
                "validated_criteria": JobSearchCriteria.model_construct(
                    role="",
                    location="Toronto",
                    country_code="ca",
                )
            },
            "invalid_validated_criteria",
        ),
    ],
)
def test_missing_or_invalid_criteria_fail_safely(state, error_code):
    result = search_planning_node(state)

    assert result["workflow_status"] == "failed"
    assert result["error"]["code"] == error_code
    assert result["error"]["retryable"] is False
    assert "search_plan" not in result


def test_search_plan_validation_failure_returns_a_controlled_error(monkeypatch):
    monkeypatch.setattr(search_planning, "DEFAULT_TARGET_POSTINGS", 0)

    result = search_planning_node({"validated_criteria": criteria()})

    assert result["workflow_status"] == "failed"
    assert result["error"]["code"] == "invalid_search_plan"
    assert result["error"]["retryable"] is False
    assert "search_plan" not in result


def test_planning_succeeds_when_title_expansion_fails(monkeypatch):
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role], "Title expansion was unavailable."),
    )

    result = search_planning_node({"validated_criteria": criteria()})

    assert result["workflow_status"] == "search_planned"
    assert result["search_plan"].title_variants == ["Data analyst"]
    assert result["search_warnings"] == ["Title expansion was unavailable."]


def test_clarification_resolved_criteria_produce_plan_through_graph(monkeypatch):
    monkeypatch.setattr(search_planning, "_current_date", lambda: date(2026, 12, 13))
    graph = create_graph()
    config = {"configurable": {"thread_id": "search-planning-resume-thread"}}

    paused = graph.invoke(
        {"original_user_request": "Find jobs in Toronto, Canada."},
        config=config,
    )
    assert "__interrupt__" in paused

    completed = graph.invoke(
        Command(resume={"answers": ["Data analyst"]}),
        config=config,
    )

    assert completed["workflow_status"] == "search_planned"
    assert completed["validated_criteria"].role == "Data analyst"
    assert isinstance(completed["search_plan"], SearchPlan)
    assert completed["search_plan"].date_from == date(2026, 11, 13)


def test_failed_planning_ends_without_running_later_nodes(monkeypatch):
    def invalid_intake(_state: AgentState) -> AgentState:
        return {
            "validated_criteria": {"role": "Data analyst"},
            "clarification_required": False,
            "workflow_status": "planning",
        }

    monkeypatch.setattr(graph_module, "intake_node", invalid_intake)
    graph = create_graph()
    config = {"configurable": {"thread_id": "failed-search-planning-thread"}}

    updates = list(
        graph.stream(
            {"original_user_request": "Any request"},
            config=config,
            stream_mode="updates",
        )
    )
    final_state = graph.get_state(config).values

    assert [next(iter(update)) for update in updates] == ["intake", "planning"]
    assert final_state["workflow_status"] == "failed"
    assert final_state["error"]["code"] == "invalid_validated_criteria"
