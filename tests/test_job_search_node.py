import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent.job_search as job_search_node_module
import agent.graph as graph_module
import agent.search_planning as search_planning
import utils.llm as llm_config
from agent.search_broadening import SearchBroadeningDecision
from agent.graph import create_graph
from agent.job_search import search_node
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    ConstraintOrigin,
    NormalizedJobPosting,
    SearchPlan,
    SearchPlanProvenance,
    SIMULATED_SOURCE_ATTRIBUTION,
)
from agent.state import MAX_SEARCH_BROADENING_RETRIES, merge_postings
from tools.job_search_tool import search_jobs


@pytest.fixture(autouse=True)
def prevent_live_search(monkeypatch):
    monkeypatch.setenv("ADZUNA_LIVE_SEARCH_ENABLED", "false")
    class FakeBoundModel:
        def invoke(self, messages):
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content="Search tool result received.")
            plan = SearchPlan.model_validate_json(messages[-1].content)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": plan.model_dump(mode="json"),
                        "id": f"dummy-search-call-{plan.target_postings}",
                    }
                ]
            )

    model = FakeBoundModel()
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: model,
    )


def make_plan():
    return SearchPlan(
        title_variants=["Dummy Analyst", "Business Analyst"],
        location="Example City",
        country_code="IN",
        target_postings=5,
    )


def make_broadenable_plan(
    *,
    search_terms=None,
    search_term_origins=None,
    date_from_origin=ConstraintOrigin.PLANNER_DEFAULT,
):
    search_terms = search_terms or []
    search_term_origins = search_term_origins or [
        ConstraintOrigin.UNKNOWN
    ] * len(search_terms)
    return SearchPlan(
        title_variants=["Dummy Analyst", "Business Analyst"],
        location="Example City",
        country_code="IN",
        date_from=date(2026, 1, 1),
        date_to=date(2026, 1, 31),
        target_postings=5,
        search_terms=search_terms,
        provenance=SearchPlanProvenance(
            title_variants=[
                ConstraintOrigin.USER_EXPLICIT,
                ConstraintOrigin.PLANNER_SUGGESTION,
            ],
            location=ConstraintOrigin.USER_EXPLICIT,
            country_code=ConstraintOrigin.DERIVED,
            date_from=date_from_origin,
            date_to=ConstraintOrigin.PLANNER_DEFAULT,
            target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            search_terms=search_term_origins,
        ),
    )


def make_posting():
    return NormalizedJobPosting(
        job_id="adzuna:in:dummy-1",
        title="Dummy Analyst",
        company="Dummy Company",
        location="Example City",
    )


def make_postings(count, prefix="adzuna:in:dummy"):
    return [
        NormalizedJobPosting(
            job_id=f"{prefix}-{index}",
            title="Dummy Analyst",
            company=f"Dummy Company {index}",
            location="Example City",
        )
        for index in range(count)
    ]


def tool_result(
    *,
    status="success",
    postings=None,
    target_reached=None,
    target_postings=5,
    skipped_count=2,
    warnings=None,
    searches_performed=None,
):
    serialized_postings = [
        posting.model_dump(mode="json") for posting in (postings or [])
    ]
    if target_reached is None:
        target_reached = len(serialized_postings) == target_postings
    result = {
        "status": status,
        "postings": serialized_postings,
        "postings_count": len(serialized_postings),
        "skipped_count": skipped_count,
        "warnings": (
            ["Dummy search warning."]
            if warnings is None
            else warnings
        ),
        "searches_performed": (
            (1 if status == "success" else 0)
            if searches_performed is None
            else searches_performed
        ),
        "target_postings": target_postings,
        "target_reached": target_reached,
    }
    if status == "success":
        result.update({
            "source_attribution": ADZUNA_SOURCE_ATTRIBUTION,
            "collection_date": "2026-12-14",
        })
    return result


def run_search_graph(monkeypatch, plan, invoke, *, thread_id):
    monkeypatch.setattr(
        graph_module,
        "search_planning_node",
        lambda state: {"search_plan": plan},
    )
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )
    monkeypatch.setattr(
        graph_module,
        "market_analysis_node",
        Mock(return_value={}),
    )
    return create_graph().invoke(
        {"original_user_request": "Find data analyst jobs in Toronto, Canada."},
        config={"configurable": {"thread_id": thread_id}},
    )


def test_search_node_invokes_structured_tool_and_populates_state(monkeypatch):
    plan = make_plan()
    posting = make_posting()
    invoke = Mock(return_value=tool_result(postings=[posting]))
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": plan})

    invoke.assert_called_once_with(plan.model_dump(mode="json"))
    assert update["postings"] == [posting]
    assert update["search_warnings"] == ["Dummy search warning."]
    assert update["skipped_count"] == 2
    assert update["search_status"] == "completed"
    assert update["searches_performed"] == 1
    assert update["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert update["collection_date"] == date(2026, 12, 14)
    assert update["target_postings"] == 5
    assert update["target_reached"] is False
    assert update["workflow_status"] == "searching"
    assert update["data_status"] == "sufficient"
    assert update["search_attempts"] == 1


def test_model_tool_call_executes_and_returns_results_to_model(monkeypatch):
    plan = make_plan()
    result = tool_result(postings=[make_posting()])
    tool_invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=tool_invoke),
    )
    tool_call_response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "args": plan.model_dump(mode="json"),
                "id": "dummy-tool-call",
            }
        ],
    )
    bound_model = Mock(
        invoke=Mock(
            side_effect=[
                tool_call_response,
                AIMessage(content="Search results received."),
            ]
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: bound_model,
    )
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy-secret")

    update = search_node({"search_plan": plan})

    tool_invoke.assert_called_once_with(plan.model_dump(mode="json"))
    assert bound_model.invoke.call_count == 2
    followup_messages = bound_model.invoke.call_args_list[1].args[0]
    assert isinstance(followup_messages[-1], ToolMessage)
    assert followup_messages[-1].tool_call_id == "dummy-tool-call"
    assert json.loads(followup_messages[-1].content) == result
    assert all(
        "dummy-secret" not in str(message)
        for call in bound_model.invoke.call_args_list
        for message in call.args[0]
    )
    assert update["postings"] == [make_posting()]


@pytest.mark.parametrize(
    "malformation",
    [
        "no_call",
        "wrong_tool",
        "changed_plan",
        "changed_provenance",
        "invalid_provenance",
        "invalid_constraints",
    ],
)
def test_malformed_model_tool_calls_are_rejected(monkeypatch, malformation):
    plan = make_plan()
    tool_invoke = Mock()
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=tool_invoke),
    )
    args = plan.model_dump(mode="json")
    tool_name = "search_jobs"
    if malformation == "no_call":
        response = AIMessage(content="I will not search.")
    else:
        if malformation == "wrong_tool":
            tool_name = "other_tool"
        else:
            if malformation == "changed_plan":
                args["location"] = "Unapproved location"
            elif malformation == "changed_provenance":
                args["provenance"]["location"] = "user_explicit"
            elif malformation == "invalid_provenance":
                args["provenance"]["location"] = "not-a-valid-origin"
            elif malformation == "invalid_constraints":
                args["date_from"] = "2026-02-01"
                args["date_to"] = "2026-01-01"
        response = AIMessage(
            content="",
            tool_calls=[
                {"name": tool_name, "args": args, "id": "bad-tool-call"}
            ],
        )
    bound_model = Mock(invoke=Mock(return_value=response))
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: bound_model,
    )

    update = search_node({"search_plan": plan})

    tool_invoke.assert_not_called()
    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_tool_call"
    assert update["error"]["message"] == (
        "The model did not provide a valid job-search tool call."
    )


@pytest.mark.parametrize(
    "include_defaults",
    [False, True],
    ids=["omitted-defaults", "explicit-defaults"],
)
def test_model_tool_call_accepts_optional_defaults(monkeypatch, include_defaults):
    plan = make_plan()
    if include_defaults:
        call_args = plan.model_dump(mode="json")
    else:
        call_args = {
            "title_variants": plan.title_variants,
            "location": plan.location,
            "country_code": plan.country_code,
            "target_postings": plan.target_postings,
        }
    assert SearchPlan.model_validate(call_args) == plan

    result = tool_result(postings=[make_posting()])
    tool_invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=tool_invoke),
    )
    bound_model = Mock(
        invoke=Mock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": call_args,
                            "id": "optional-defaults-tool-call",
                        }
                    ],
                ),
                AIMessage(content="Search results received."),
            ]
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: bound_model,
    )

    update = search_node({"search_plan": plan})

    tool_invoke.assert_called_once_with(plan.model_dump(mode="json"))
    assert update["workflow_status"] == "searching"
    assert update["search_status"] == "completed"
    assert update["postings"] == [make_posting()]


def test_model_invocation_timeout_is_sanitized_without_running_tool(monkeypatch):
    tool_invoke = Mock()
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=tool_invoke),
    )
    model = Mock(
        invoke=Mock(
            side_effect=TimeoutError(
                "OPENAI_API_KEY=secret-value https://private.example/request"
            )
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: model,
    )

    update = search_node({"search_plan": make_plan()})

    tool_invoke.assert_not_called()
    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["message"] == "The job search could not be completed."
    assert "secret-value" not in str(update)
    assert "private.example" not in str(update)


def test_post_search_model_timeout_preserves_validated_tool_results(monkeypatch):
    plan = make_plan()
    posting = make_posting()
    result = tool_result(postings=[posting])
    tool_invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=tool_invoke),
    )
    model = Mock(
        invoke=Mock(
            side_effect=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": plan.model_dump(mode="json"),
                            "id": "dummy-tool-call",
                        }
                    ],
                ),
                TimeoutError("OPENAI_API_KEY=secret"),
            ]
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "get_job_search_bound_model",
        lambda: model,
    )

    update = search_node({"search_plan": plan})

    tool_invoke.assert_called_once()
    assert update["workflow_status"] == "searching"
    assert update["postings"] == [posting]
    assert any(
        "post-search response" in warning
        for warning in update["search_warnings"]
    )
    assert "secret" not in str(update)


def test_disabled_search_is_not_reported_as_a_populated_success(monkeypatch):
    plan = make_plan()
    invoke = Mock(return_value=tool_result(
        status="disabled",
        postings=[],
        target_reached=False,
        skipped_count=0,
    ))
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": plan})

    assert update["search_status"] == "disabled"
    assert update["workflow_status"] == "search_planned"
    assert "postings" not in update
    assert update["target_reached"] is False
    assert update["searches_performed"] == 0
    assert update.get("data_status") != "sufficient"


def test_search_with_fewer_postings_than_requested_is_successful_but_incomplete(
    monkeypatch,
):
    invoke = Mock(
        return_value=tool_result(
            postings=[make_posting()],
            target_reached=False,
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["search_status"] == "completed"
    assert update["postings"]
    assert update["target_reached"] is False
    assert update["target_postings"] == 5
    assert update["data_status"] == "sufficient"


def test_tool_failure_is_sanitized_in_state(monkeypatch):
    invoke = Mock(
        side_effect=ToolException("ADZUNA_APP_KEY=secret; request URL details")
    )
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "job_search_failed"
    assert update["error"]["message"] == "The job search could not be completed."
    assert "secret" not in str(update)
    assert "request URL" not in str(update)
    assert update["search_attempts"] == 1
    assert update.get("data_status") != "sufficient"


def test_unexpected_tool_exception_is_sanitized_in_state(monkeypatch):
    invoke = Mock(
        side_effect=RuntimeError(
            "OPENAI_API_KEY=fake-key https://private.example/request?token=fake"
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "job_search_failed"
    assert update["error"]["message"] == "The job search could not be completed."
    assert "fake-key" not in str(update)
    assert "private.example" not in str(update)
    assert "token=fake" not in str(update)
    assert update.get("data_status") != "sufficient"


def test_malformed_posting_data_returns_controlled_failure(monkeypatch):
    result = tool_result()
    result["postings"] = [{"job_id": "missing-required-fields"}]
    result["postings_count"] = 1
    result["target_reached"] = False
    invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_result"


def test_malformed_retry_result_preserves_earlier_successful_data(monkeypatch):
    plan = make_broadenable_plan()
    posting = make_posting()
    malformed = tool_result(warnings=["Malformed attempt warning."])
    malformed["postings"] = [{"job_id": "missing-required-fields"}]
    malformed["postings_count"] = 1
    malformed["target_reached"] = False
    invoke = Mock(
        side_effect=[
            tool_result(postings=[posting], warnings=["First attempt warning."]),
            malformed,
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="malformed-retry-result",
    )

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_result"
    assert update["postings"] == [posting]
    assert update["search_warnings"] == ["First attempt warning."]
    assert update["search_attempts"] == 2
    assert update["broadening_retries"] == 1


def test_disabled_result_with_nonzero_search_count_is_rejected(monkeypatch):
    result = tool_result(
        status="disabled",
        postings=[],
        target_reached=False,
        skipped_count=0,
    )
    result["searches_performed"] = 1
    invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_result"


@pytest.mark.parametrize(
    "changes",
    [
        {"postings_count": 2},
        {"searches_performed": 0},
        {"searches_performed": 3},
        {"skipped_count": 5001},
        {"target_reached": True},
        {"target_postings": 6},
        {"collection_date": None},
        {"collection_date": "not-a-date"},
        {"source_attribution": ""},
        {"source_attribution": SIMULATED_SOURCE_ATTRIBUTION},
        {"status": "disabled"},
        {"status": []},
    ],
)
def test_inconsistent_tool_metadata_is_rejected(monkeypatch, changes):
    result = tool_result(postings=[make_posting()], target_reached=False)
    result.update(changes)
    invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_result"


def test_successful_underfilled_search_remains_valid(monkeypatch):
    result = tool_result(
        postings=[make_posting()],
        target_reached=False,
    )
    invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["workflow_status"] == "searching"
    assert update["search_status"] == "completed"
    assert update["postings"] == [make_posting()]
    assert update["target_postings"] == 5
    assert update["target_reached"] is False


def test_legacy_success_result_without_source_metadata_remains_compatible(
    monkeypatch,
):
    result = tool_result(postings=[make_posting()])
    result.pop("source_attribution")
    result.pop("collection_date")
    invoke = Mock(return_value=result)
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({"search_plan": make_plan()})

    assert update["search_status"] == "completed"
    assert "source_attribution" not in update
    assert "collection_date" not in update


def test_missing_plan_fails_without_invoking_tool(monkeypatch):
    invoke = Mock()
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )

    update = search_node({})

    invoke.assert_not_called()
    assert update["workflow_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_plan"


@pytest.mark.parametrize(
    ("counter", "value"),
    [
        ("skipped_count", True),
        ("searches_performed", True),
        ("search_attempts", True),
        ("broadening_retries", True),
        ("skipped_count", -1),
        ("searches_performed", -1),
        ("search_attempts", -1),
        ("broadening_retries", -1),
        ("skipped_count", "0"),
        ("searches_performed", "0"),
        ("search_attempts", "0"),
        ("broadening_retries", "0"),
        ("skipped_count", 0.0),
        ("searches_performed", 0.0),
        ("search_attempts", 0.0),
        ("broadening_retries", 0.0),
        ("broadening_retries", MAX_SEARCH_BROADENING_RETRIES + 1),
    ],
)
def test_invalid_incoming_search_counters_fail_before_tool_invocation(
    monkeypatch,
    counter,
    value,
):
    invoke = Mock()
    monkeypatch.setattr(job_search_node_module, "search_jobs", Mock(invoke=invoke))

    update = search_node({"search_plan": make_plan(), counter: value})

    invoke.assert_not_called()
    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["error"]["code"] == "invalid_search_state"
    assert update["error"]["message"] == (
        "Search state counters are invalid or exceed the configured retry limit."
    )
    assert str(value) not in update["error"]["message"]


def test_zero_incoming_search_counters_are_valid(monkeypatch):
    invoke = Mock(return_value=tool_result(postings=[make_posting()]))
    monkeypatch.setattr(job_search_node_module, "search_jobs", Mock(invoke=invoke))
    state = {
        "search_plan": make_plan(),
        "skipped_count": 0,
        "searches_performed": 0,
        "search_attempts": 0,
        "broadening_retries": 0,
    }

    update = search_node(state)

    invoke.assert_called_once()
    assert update["workflow_status"] == "searching"
    assert update["search_attempts"] == 1
    assert update["broadening_retries"] == 0


def test_graph_reaches_job_search_and_runs_a_bounded_broadening_retry(
    monkeypatch,
):
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role], None),
    )
    posting = make_posting()
    invoke = Mock(
        return_value=tool_result(
            postings=[posting],
            target_reached=False,
            target_postings=100,
        )
    )
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=invoke),
    )
    analysis_node = Mock(return_value={})
    monkeypatch.setattr(graph_module, "market_analysis_node", analysis_node)
    graph = create_graph()

    state = graph.invoke(
        {
            "original_user_request": "Find data analyst jobs in Toronto, Canada."
        },
        config={"configurable": {"thread_id": "job-search-node-thread"}},
    )

    assert state["workflow_status"] == "search_completed"
    assert state["search_status"] == "completed"
    assert state["postings"] == [posting]
    assert invoke.call_count == 2
    assert state["search_attempts"] == 2
    assert state["broadening_retries"] == 1
    assert state["data_status"] == "sufficient"
    analysis_node.assert_called_once()


def test_graph_zero_results_complete_as_insufficient_without_market_brief(
    monkeypatch,
):
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role], None),
    )
    invoke = Mock(
        side_effect=[
            tool_result(postings=[], target_postings=100),
            tool_result(postings=[], target_postings=100),
        ]
    )
    monkeypatch.setattr(job_search_node_module, "search_jobs", Mock(invoke=invoke))

    state = create_graph().invoke(
        {
            "original_user_request": "Find data analyst jobs in Toronto, Canada."
        },
        config={"configurable": {"thread_id": "zero-search-results-thread"}},
    )

    assert invoke.call_count == 2
    assert state["workflow_status"] == "completed"
    assert state["search_status"] == "completed"
    assert state["data_status"] == "insufficient"
    assert state["postings"] == []
    assert state["target_reached"] is False
    assert state["search_attempts"] == 2
    assert state["broadening_retries"] == 1
    assert any(
        "No matching postings were found under the permitted search constraints."
        in warning
        for warning in state["search_warnings"]
    )
    for output_key in ("market_brief", "json_output", "markdown_output"):
        assert output_key not in state


def test_initial_search_reaching_target_does_not_retry(monkeypatch):
    plan = make_broadenable_plan()
    invoke = Mock(
        return_value=tool_result(
            postings=make_postings(5),
            target_reached=True,
        )
    )
    monkeypatch.setattr(job_search_node_module, "search_jobs", Mock(invoke=invoke))

    update = search_node({"search_plan": plan})

    invoke.assert_called_once_with(plan.model_dump(mode="json"))
    assert update["target_reached"] is True
    assert update["workflow_status"] == "searching"
    assert update["search_status"] == "completed"
    assert update["search_attempts"] == 1
    assert update["broadening_retries"] == 0
    assert update["data_status"] == "sufficient"


def test_underfilled_search_executes_one_approved_retry(monkeypatch):
    plan = make_broadenable_plan()
    first_plan = plan
    invoke = Mock(
        side_effect=[
            tool_result(postings=[make_posting()], warnings=["First warning."]),
            tool_result(
                postings=[make_postings(1, "adzuna:in:second")[0]],
                warnings=["Second warning."],
            ),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="one-approved-broadening-retry",
    )

    assert invoke.call_count == 2
    first_call_plan = SearchPlan.model_validate(invoke.call_args_list[0].args[0])
    second_call_plan = SearchPlan.model_validate(invoke.call_args_list[1].args[0])
    assert first_call_plan == first_plan
    assert second_call_plan.date_from is None
    assert second_call_plan.target_postings == plan.target_postings
    assert update["search_attempts"] == 2
    assert update["broadening_retries"] == 1
    assert update["searches_performed"] == 2
    assert update["skipped_count"] == 4
    assert update["target_reached"] is False
    assert update["search_warnings"] == [
        "First warning.",
        "Second warning.",
        "No further provenance-approved broadening operation is available; "
        "the current search plan was preserved.",
        "Search results are incomplete: collected 2 of 5 unique requested postings.",
    ]


def test_retry_limit_preserves_partial_results_and_explains_incompleteness(
    monkeypatch,
):
    plan = make_broadenable_plan(
        search_terms=["optional term"],
        search_term_origins=[ConstraintOrigin.PLANNER_SUGGESTION],
    )
    invoke = Mock(
        side_effect=[
            tool_result(postings=[make_posting()]),
            tool_result(postings=make_postings(1, "adzuna:in:second")),
            tool_result(postings=make_postings(1, "adzuna:in:third")),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="two-approved-broadening-retries",
    )

    assert invoke.call_count == 3
    plans = [
        SearchPlan.model_validate(call.args[0])
        for call in invoke.call_args_list
    ]
    assert plans[0].search_terms == ["optional term"]
    assert plans[1].search_terms == []
    assert plans[1].date_from is not None
    assert plans[2].date_from is None
    assert update["search_attempts"] == 3
    assert update["broadening_retries"] == 2
    assert update["target_reached"] is False
    assert update["workflow_status"] == "search_completed"
    assert update["search_status"] == "completed"
    assert len(update["postings"]) == 3
    assert update["data_status"] == "sufficient"
    assert any("incomplete" in warning for warning in update["search_warnings"])
    assert any(
        "Maximum search-broadening retries" in warning
        for warning in update["search_warnings"]
    )


def test_zero_results_after_retries_complete_with_clear_warning(monkeypatch):
    plan = make_broadenable_plan(
        search_terms=["optional term"],
        search_term_origins=[ConstraintOrigin.PLANNER_SUGGESTION],
    )
    invoke = Mock(
        side_effect=[
            tool_result(postings=[]),
            tool_result(postings=[]),
            tool_result(postings=[]),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="zero-results-after-broadening",
    )

    assert invoke.call_count == 3
    assert update["workflow_status"] == "completed"
    assert update["search_status"] == "completed"
    assert update["data_status"] == "insufficient"
    assert update["postings"] == []
    assert update["target_reached"] is False
    assert update["search_attempts"] == 3
    assert update["broadening_retries"] == 2
    assert any(
        "No matching postings were found under the permitted search constraints."
        in warning
        for warning in update["search_warnings"]
    )
    for output_key in ("market_brief", "json_output", "markdown_output"):
        assert output_key not in update


def test_successful_search_with_zero_postings_is_insufficient(monkeypatch):
    plan = make_plan()
    invoke = Mock(return_value=tool_result(postings=[]))
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="zero-postings-insufficient",
    )

    assert update["workflow_status"] == "completed"
    assert update["search_status"] == "completed"
    assert update["data_status"] == "insufficient"
    assert update["postings"] == []
    assert update["target_reached"] is False
    assert update["search_attempts"] == 1
    assert any(
        "No matching postings were found under the permitted search constraints."
        in warning
        for warning in update["search_warnings"]
    )
    for output_key in ("market_brief", "json_output", "markdown_output"):
        assert output_key not in update


def test_no_safe_broadening_change_stops_after_initial_search(monkeypatch):
    plan = make_broadenable_plan(
        date_from_origin=ConstraintOrigin.USER_EXPLICIT,
    )
    invoke = Mock(return_value=tool_result(postings=[make_posting()]))
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="no-safe-broadening",
    )

    invoke.assert_called_once()
    assert update["search_attempts"] == 1
    assert update["broadening_retries"] == 0
    assert (
        "No provenance-approved broadening operation is available; "
        "the search constraints were preserved."
        in update["search_warnings"]
    )
    assert any("incomplete" in item for item in update["search_warnings"])
    assert update["data_status"] == "sufficient"


def test_disabled_search_stops_without_broadening(monkeypatch):
    plan = make_broadenable_plan()
    invoke = Mock(
        return_value=tool_result(
            status="disabled",
            postings=[],
            target_reached=False,
            skipped_count=0,
            warnings=["Search disabled."],
        )
    )
    monkeypatch.setattr(job_search_node_module, "search_jobs", Mock(invoke=invoke))

    update = search_node({"search_plan": plan})

    invoke.assert_called_once()
    assert update["search_status"] == "disabled"
    assert update["workflow_status"] == "search_planned"
    assert update["search_attempts"] == 1
    assert update["broadening_retries"] == 0
    assert "postings" not in update


def test_disabled_retry_preserves_partial_success_and_reports_incomplete_results(
    monkeypatch,
):
    plan = make_broadenable_plan()
    posting = make_posting()
    invoke = Mock(
        side_effect=[
            tool_result(postings=[posting], warnings=["First attempt warning."]),
            tool_result(
                status="disabled",
                postings=[],
                target_reached=False,
                skipped_count=0,
                warnings=["First attempt warning.", "Disabled retry warning."],
            ),
        ]
    )
    broadening = Mock(wraps=job_search_node_module.plan_search_broadening)
    monkeypatch.setattr(job_search_node_module, "plan_search_broadening", broadening)

    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="disabled-after-partial-success",
    )

    assert invoke.call_count == 2
    assert broadening.call_count >= 1
    assert update["workflow_status"] == "search_planned"
    assert update["search_status"] == "disabled"
    assert update["postings"] == [posting]
    assert update["target_reached"] is False
    assert update["search_warnings"] == [
        "First attempt warning.",
        "Disabled retry warning.",
    ]
    assert update["data_status"] == "sufficient"
    assert update["search_attempts"] == 2
    assert update["searches_performed"] == 1
    assert update["skipped_count"] == 2
    assert update["broadening_retries"] == 1


def test_disabled_retry_after_successful_zero_results_remains_disabled(monkeypatch):
    plan = make_broadenable_plan()
    invoke = Mock(
        side_effect=[
            tool_result(postings=[], warnings=["Successful empty attempt."]),
            tool_result(
                status="disabled",
                postings=[],
                target_reached=False,
                skipped_count=0,
                warnings=["Disabled retry."],
            ),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="disabled-after-zero-success",
    )

    assert invoke.call_count == 2
    assert update["workflow_status"] == "search_planned"
    assert update["search_status"] == "disabled"
    assert update["data_status"] == "insufficient"
    assert update["postings"] == []
    assert update["search_attempts"] == 2
    assert update["searches_performed"] == 1
    assert update["broadening_retries"] == 1
    assert update["search_warnings"] == [
        "Successful empty attempt.",
        "Disabled retry.",
    ]
    assert not any(
        "No matching postings were found" in warning
        for warning in update["search_warnings"]
    )


def test_target_reached_before_disabled_retry_stops_without_second_attempt(
    monkeypatch,
):
    plan = make_broadenable_plan()
    invoke = Mock(
        side_effect=[
            tool_result(postings=make_postings(5), target_reached=True),
            tool_result(
                status="disabled",
                postings=[],
                target_reached=False,
                skipped_count=0,
            ),
        ]
    )
    broadening = Mock()
    monkeypatch.setattr(graph_module, "plan_search_broadening", broadening)
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="target-before-disabled-retry",
    )

    invoke.assert_called_once()
    broadening.assert_not_called()
    assert update["workflow_status"] == "search_completed"
    assert update["search_status"] == "completed"
    assert update["target_reached"] is True
    assert len(update["postings"]) == 5
    assert update["data_status"] == "sufficient"
    assert update["search_attempts"] == 1
    assert update["searches_performed"] == 1
    assert update["broadening_retries"] == 0
    assert not any("incomplete" in warning for warning in update["search_warnings"])


def test_duplicate_postings_and_warnings_are_deduplicated_across_attempts(
    monkeypatch,
):
    plan = make_broadenable_plan()
    original = make_posting()
    duplicate = original.model_copy(
        update={"title": "Different Dummy Title", "company": "Other Dummy Company"}
    )
    second = make_postings(1, "adzuna:in:second")[0]
    invoke = Mock(
        side_effect=[
            tool_result(postings=[original], warnings=["Repeated warning."]),
            tool_result(
                postings=[duplicate, second],
                warnings=["Repeated warning.", "Later warning."],
            ),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="deduplicate-between-attempts",
    )

    assert [posting.job_id for posting in update["postings"]] == [
        original.job_id,
        second.job_id,
    ]
    assert update["postings"][0] == original
    assert update["search_warnings"] == [
        "Repeated warning.",
        "Later warning.",
        "No further provenance-approved broadening operation is available; "
        "the current search plan was preserved.",
        "Search results are incomplete: collected 2 of 5 unique requested postings.",
    ]
    assert update["target_reached"] is False


def test_later_retry_failure_preserves_earlier_postings_and_warnings(monkeypatch):
    plan = make_broadenable_plan()
    posting = make_posting()
    invoke = Mock(
        side_effect=[
            tool_result(postings=[posting], warnings=["First warning."]),
            ToolException("ADZUNA_APP_KEY=secret"),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="later-search-attempt-failure",
    )

    assert update["workflow_status"] == "failed"
    assert update["search_status"] == "failed"
    assert update["postings"] == [posting]
    assert update["search_warnings"] == ["First warning."]
    assert update["search_attempts"] == 2
    assert update["broadening_retries"] == 1
    assert update["error"]["message"] == "The job search could not be completed."
    assert "secret" not in str(update)


def test_repeated_search_plan_is_never_executed_twice(monkeypatch):
    plan = make_broadenable_plan()
    invoke = Mock(return_value=tool_result(postings=[make_posting()]))
    repeated_decision = lambda **kwargs: SearchBroadeningDecision(
            should_broaden=True,
            updated_search_plan=plan,
            retry_count=kwargs["retry_count"] + 1,
            constraints_changed=["search_terms"],
        )
    monkeypatch.setattr(job_search_node_module, "plan_search_broadening", repeated_decision)
    monkeypatch.setattr(graph_module, "plan_search_broadening", repeated_decision)

    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="repeated-search-plan",
    )

    invoke.assert_called_once()
    assert update["search_attempts"] == 1
    assert update["broadening_retries"] == 0
    assert any("repeated SearchPlan" in item for item in update["search_warnings"])


def test_target_reached_after_retry_stops_immediately(monkeypatch):
    plan = make_broadenable_plan()
    graph_broadening = Mock(wraps=graph_module.plan_search_broadening)
    node_broadening = Mock(wraps=job_search_node_module.plan_search_broadening)
    monkeypatch.setattr(graph_module, "plan_search_broadening", graph_broadening)
    monkeypatch.setattr(job_search_node_module, "plan_search_broadening", node_broadening)
    invoke = Mock(
        side_effect=[
            tool_result(postings=[make_posting()]),
            tool_result(postings=make_postings(4, "adzuna:in:retry")),
        ]
    )
    update = run_search_graph(
        monkeypatch,
        plan,
        invoke,
        thread_id="target-reached-after-retry",
    )

    assert invoke.call_count == 2
    assert graph_broadening.call_count == 1
    assert node_broadening.call_count == 1
    assert update["target_reached"] is True
    assert update["workflow_status"] == "search_completed"
    assert update["search_status"] == "completed"
    assert len(update["postings"]) == 5
    assert update["data_status"] == "sufficient"
    assert update["search_attempts"] == 2
    assert update["broadening_retries"] == 1


@pytest.mark.parametrize("posting_count", [5, 7])
def test_incoming_state_at_or_above_target_skips_search_and_preserves_counters(
    monkeypatch,
    posting_count,
):
    plan = make_plan()
    existing_postings = make_postings(posting_count)
    search_invoke = Mock()
    broadening = Mock()
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=search_invoke),
    )
    monkeypatch.setattr(job_search_node_module, "plan_search_broadening", broadening)
    state = {
        "search_plan": plan,
        "postings": existing_postings,
        "search_warnings": ["Existing warning.", "Existing warning."],
        "skipped_count": 8,
        "searches_performed": 3,
        "search_attempts": 2,
        "broadening_retries": 1,
    }

    update = search_node(state)

    search_invoke.assert_not_called()
    broadening.assert_not_called()
    assert update["workflow_status"] == "searching"
    assert update["search_status"] == "completed"
    assert update["postings"] == existing_postings
    assert update["search_warnings"] == ["Existing warning."]
    assert update["target_reached"] is True
    assert update["data_status"] == "sufficient"
    assert update["search_attempts"] == 2
    assert update["searches_performed"] == 3
    assert update["broadening_retries"] == 1
    assert merge_postings(state["postings"], update["postings"]) == existing_postings


def test_duplicate_incoming_job_ids_do_not_satisfy_target(monkeypatch):
    plan = make_plan()
    existing_postings = make_postings(4)
    duplicate = existing_postings[0].model_copy(
        update={"title": "Different Dummy Title"}
    )
    search_invoke = Mock(
        return_value=tool_result(
            status="disabled",
            postings=[],
            target_reached=False,
            skipped_count=0,
        )
    )
    broadening = Mock()
    monkeypatch.setattr(
        job_search_node_module,
        "search_jobs",
        Mock(invoke=search_invoke),
    )
    monkeypatch.setattr(job_search_node_module, "plan_search_broadening", broadening)

    update = search_node(
        {
            "search_plan": plan,
            "postings": [*existing_postings, duplicate],
        }
    )

    search_invoke.assert_called_once()
    broadening.assert_not_called()
    assert update["target_reached"] is False
    assert update["search_attempts"] == 1
    assert len(update["postings"]) == 4
    assert len({posting.job_id for posting in update["postings"]}) == 4


def test_llm_factory_binds_search_tool_without_executing_it(monkeypatch):
    model = Mock()
    bound_model = object()
    model.bind_tools.return_value = bound_model
    monkeypatch.setattr(llm_config, "get_chat_model", lambda: model)

    result = llm_config.get_job_search_bound_model()

    assert result is bound_model
    model.bind_tools.assert_called_once_with([search_jobs])
