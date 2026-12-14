import os
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from samples.scenario_runner import _actual_broadening_steps, run_sample_scenario
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    SIMULATED_SOURCE_ATTRIBUTION,
    ConstraintOrigin,
    JobSearchCriteria,
    MarketBrief,
    SearchPlan,
)


def test_data_analyst_bangalore_sample_runs_complete_graph_deterministically():
    first = run_sample_scenario("data_analyst_bangalore")
    second = run_sample_scenario("data_analyst_bangalore")

    state = first.state
    criteria = state["validated_criteria"]
    assert criteria.role == "Data Analyst"
    assert criteria.location == "Bangalore"
    assert criteria.country_code == "in"
    assert state["clarification_questions"] == []
    assert state["workflow_status"] == "completed"
    assert state["search_status"] == "completed"
    assert state["data_status"] == "sufficient"
    assert state["search_attempts"] == 2
    assert state["broadening_retries"] == 1
    assert len(state["postings"]) == 3
    postings_by_id = {posting.job_id: posting for posting in state["postings"]}
    first_salary_posting = postings_by_id["adzuna:in:sim-data-analyst-001"]
    second_salary_posting = postings_by_id["adzuna:in:sim-data-analyst-002"]
    no_salary_posting = postings_by_id["adzuna:in:sim-data-analyst-003"]
    assert first_salary_posting.company == "Fictional Sample Analytics One"
    assert first_salary_posting.title == "Data Analyst"
    assert second_salary_posting.company == "Fictional Sample Insights Two"
    assert second_salary_posting.salary_min == Decimal("1000000")
    assert no_salary_posting.salary_min is None
    assert no_salary_posting.salary_max is None
    assert all(
        posting.company != "Fictional Duplicate Record"
        for posting in state["postings"]
    )
    compensation = state["compensation_analysis"]
    assert compensation.total_postings == 3
    assert compensation.salary_disclosed_postings == 2
    assert compensation.disclosure_rate_percent == Decimal("66.67")
    assert len(compensation.salary_distributions) == 1
    distribution = compensation.salary_distributions[0]
    assert (distribution.currency, distribution.period) == ("INR", "annual")
    assert distribution.sample_count == 2
    assert distribution.p25 == Decimal("1087500")
    assert distribution.median == Decimal("1125000")
    assert distribution.p75 == Decimal("1162500")

    plans = [
        SearchPlan.model_validate_json(value)
        for value in state["executed_search_plans"]
    ]
    assert len(plans) == 2
    assert plans[0].date_from is not None
    assert plans[0].provenance.date_from is ConstraintOrigin.PLANNER_DEFAULT
    assert plans[1].date_from is None
    assert "Genuine broadening retries: 1" in first.report
    assert "removed the planner-default lower date bound (date_from)" in first.report
    assert (
        "No provenance-approved broadening operation is available;"
        not in first.report
    )
    assert (
        "No further provenance-approved broadening operation is available;"
        in first.report
    )

    assert state["demand_analysis"]["posting_count"] == 3
    assert isinstance(state["market_brief"], MarketBrief)
    assert state["market_brief"].run_notes.postings_analysed == 3
    assert state["source_attribution"] == SIMULATED_SOURCE_ATTRIBUTION
    assert state["collection_date"] is None
    assert state["market_brief"].source_attribution == SIMULATED_SOURCE_ATTRIBUTION
    assert state["market_brief"].collection_date is None
    assert SIMULATED_SOURCE_ATTRIBUTION in first.report
    assert ADZUNA_SOURCE_ATTRIBUTION not in first.report
    assert '"collection_date": null' in first.report
    assert state["market_brief"].run_notes.questions_asked == []
    assert state["markdown_output"] in first.report
    assert first.state["json_output"] in first.report
    assert first.report == second.report
    assert first.api_response_calls == state["searches_performed"] == 2
    assert first.http_session_creations == 0
    assert first.network_connection_attempts == 0
    assert all(first.mocked_llm_invocations.values())
    assert len(first.graph_inputs) == 1
    assert first.graph_inputs[0] == {
        "original_user_request": "Data Analyst, Bangalore"
    }
    assert first.graph_configs[0]["configurable"]["thread_id"] == (
        "sample-data_analyst_bangalore"
    )
    assert first.report.startswith(
        "# SIMULATED DATA — NOT LIVE MARKET RESULTS"
    )
    assert "Fictional Sample Analytics One" in first.report
    assert "salary disclosure: 2/3 postings (66.67%)" in first.report.casefold()
    assert (
        "INR annual: median 1125000.0; "
        "p25-p75 1087500.00-1162500.00" in first.report
    )


def test_engineer_texas_sample_resumes_same_graph_thread_and_analyzes(caplog):
    execution = run_sample_scenario("engineer_texas")
    state = execution.state

    assert state["original_user_request"] == "Engineer, Texas"
    assert state["clarification_questions"] == [
        "Which engineering specialty do you mean (for example, software, mechanical, "
        "electrical, or another engineering discipline)?",
        "Should I search all of Texas or a specific city within it? "
        "If a city, provide its name.",
    ]
    assert state["clarification_answers"] == ["Software", "Statewide"]
    assert isinstance(state["validated_criteria"], JobSearchCriteria)
    assert isinstance(state["search_plan"], SearchPlan)
    assert state["validated_criteria"].role == "Software engineer"
    assert state["validated_criteria"].location == "Texas"
    assert state["validated_criteria"].country_code == "us"
    assert state["workflow_status"] == "completed"
    assert state["search_status"] == "completed"
    assert len(state["postings"]) == 3
    assert state["market_brief"].run_notes.questions_asked == (
        state["clarification_questions"]
    )
    assert state["market_brief"].run_notes.answers_received == [
        "Software",
        "Statewide",
    ]
    assert state["market_brief"].source_attribution == SIMULATED_SOURCE_ATTRIBUTION
    assert state["market_brief"].collection_date is None
    assert SIMULATED_SOURCE_ATTRIBUTION in execution.report
    assert ADZUNA_SOURCE_ATTRIBUTION not in execution.report
    assert state["markdown_output"] in execution.report
    assert state["json_output"] in execution.report
    assert len(execution.graph_inputs) == 2
    assert isinstance(execution.graph_inputs[1], Command)
    assert execution.graph_inputs[1].resume == {
        "answers": ["Software", "Statewide"]
    }
    thread_ids = [
        config["configurable"]["thread_id"]
        for config in execution.graph_configs
    ]
    assert thread_ids == ["sample-engineer_texas"] * 2
    assert execution.http_session_creations == 0
    assert execution.network_connection_attempts == 0
    assert all(execution.mocked_llm_invocations.values())
    assert "Deserializing unregistered type" not in caplog.text
    assert "Blocked deserialization" not in caplog.text
    assert "SIMULATED DATA — NOT LIVE MARKET RESULTS" in execution.report
    assert (
        "No provenance-approved broadening operation is available;"
        not in execution.report
    )
    assert (
        "No further provenance-approved broadening operation is available;"
        in execution.report
    )
    assert "Fictional Sample Software One" in execution.report


def test_repeated_search_plan_is_not_reported_as_broadening():
    execution = run_sample_scenario("data_analyst_bangalore")
    repeated_plan = execution.state["executed_search_plans"][0]
    state = {
        "executed_search_plans": [repeated_plan, repeated_plan],
        "broadening_retries": 0,
    }

    assert _actual_broadening_steps(state) == []

    state["broadening_retries"] = 1
    with pytest.raises(
        ValueError,
        match="broadening retry counter does not match",
    ):
        _actual_broadening_steps(state)


def test_sample_runs_do_not_change_live_search_environment(monkeypatch):
    monkeypatch.setenv("ADZUNA_LIVE_SEARCH_ENABLED", "false")

    run_sample_scenario("data_analyst_bangalore")

    assert os.environ["ADZUNA_LIVE_SEARCH_ENABLED"] == "false"


def test_sample_entry_points_write_the_required_files(tmp_path, monkeypatch):
    from samples import scenario_runner

    monkeypatch.setattr(
        scenario_runner,
        "__file__",
        str(tmp_path / "scenario_runner.py"),
    )

    output_path = scenario_runner.write_sample_output("data_analyst_bangalore")

    assert output_path == tmp_path / "data_analyst_bangalore.md"
    assert output_path.read_text(encoding="utf-8").startswith(
        "# SIMULATED DATA — NOT LIVE MARKET RESULTS"
    )
