import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.cli import main, run_cli


def test_cli_accepts_request_and_resumes_same_thread_across_interruptions():
    first_interrupt = SimpleNamespace(
        value={"questions": ["Which role should I search for?"]}
    )
    second_interrupt = SimpleNamespace(
        value={"questions": ["Which city should I search in?"]}
    )
    graph = Mock()
    graph.invoke.side_effect = [
        {"__interrupt__": [first_interrupt]},
        {"__interrupt__": [second_interrupt]},
        {"markdown_output": "# Market brief\n\nEvidence-based summary."},
    ]
    output = Mock()

    result = run_cli(
        "Find jobs in Toronto",
        input_fn=Mock(side_effect=["Data analyst", "Toronto, Canada"]),
        output_fn=output,
        graph_factory=lambda: graph,
        thread_id="cli-thread",
    )

    assert result == 0
    assert graph.invoke.call_count == 3
    first_call, second_call, third_call = graph.invoke.call_args_list
    assert first_call.args[0] == {
        "original_user_request": "Find jobs in Toronto"
    }
    assert second_call.args[0] == Command(
        resume={"answers": ["Data analyst"]}
    )
    assert third_call.args[0] == Command(
        resume={"answers": ["Toronto, Canada"]}
    )
    assert first_call.kwargs["config"] == second_call.kwargs["config"]
    assert second_call.kwargs["config"] == third_call.kwargs["config"]
    assert first_call.kwargs["config"]["configurable"]["thread_id"] == "cli-thread"
    assert output.call_args_list[-1].args[0] == (
        "# Market brief\n\nEvidence-based summary."
    )


def test_cli_prompts_for_request_when_no_argument_is_supplied():
    graph = Mock()
    graph.invoke.return_value = {"search_status": "disabled"}
    input_fn = Mock(return_value="Data Analyst, Bangalore")
    output = Mock()

    result = run_cli(
        input_fn=input_fn,
        output_fn=output,
        graph_factory=lambda: graph,
        thread_id="prompted-request",
    )

    assert result == 0
    input_fn.assert_called_once_with("Job-market request: ")
    assert graph.invoke.call_args.args[0] == {
        "original_user_request": "Data Analyst, Bangalore"
    }


def test_cli_reports_disabled_search_without_a_brief():
    output = Mock()

    result = run_cli(
        "Data Analyst, Bangalore",
        output_fn=output,
        graph_factory=lambda: _graph_for_state(
            {"search_status": "disabled", "postings": []}
        ),
    )

    assert result == 0
    assert "disabled by default" in output.call_args.args[0]
    assert "No market brief was generated." in output.call_args.args[0]


def test_cli_reports_failed_search_without_exposing_error_details():
    output = Mock()

    result = run_cli(
        "Data Analyst, Bangalore",
        output_fn=output,
        graph_factory=lambda: _graph_for_state(
            {
                "search_status": "failed",
                "postings": [],
                "error": {"message": "API key=should-not-be-printed"},
            }
        ),
    )

    assert result == 1
    assert "failed" in output.call_args.args[0].casefold()
    assert "should-not-be-printed" not in str(output.call_args_list)


def test_cli_reports_zero_postings_without_fabricating_a_brief():
    output = Mock()

    result = run_cli(
        "Data Analyst, Bangalore",
        output_fn=output,
        graph_factory=lambda: _graph_for_state(
            {"search_status": "completed", "postings": []}
        ),
    )

    assert result == 0
    assert "zero postings" in output.call_args.args[0]
    assert "No market brief was generated." in output.call_args.args[0]


def test_cli_rejects_empty_request_without_invoking_graph():
    graph_factory = Mock()
    output = Mock()

    result = run_cli(
        " ",
        output_fn=output,
        graph_factory=graph_factory,
    )

    assert result == 2
    graph_factory.assert_not_called()
    assert "non-empty" in output.call_args.args[0]


def test_main_accepts_request_as_positional_argument(monkeypatch):
    run = Mock(return_value=0)
    monkeypatch.setattr("agent.cli.run_cli", run)

    assert main(["Data Analyst, Bangalore"]) == 0
    run.assert_called_once_with("Data Analyst, Bangalore")


def test_cli_sanitizes_graph_factory_exception():
    output = Mock()
    graph_factory = Mock(
        side_effect=RuntimeError("OPENAI_API_KEY=do-not-display")
    )

    result = run_cli(
        "Data Analyst, Bangalore",
        output_fn=output,
        graph_factory=graph_factory,
    )

    assert result == 1
    assert output.call_args.args[0] == (
        "The workflow encountered an unexpected error. No details were displayed."
    )
    assert "do-not-display" not in str(output.call_args_list)


def test_cli_sanitizes_initial_graph_invocation_exception():
    graph = Mock()
    graph.invoke.side_effect = RuntimeError("API key=do-not-display")
    output = Mock()

    result = run_cli(
        "Data Analyst, Bangalore",
        output_fn=output,
        graph_factory=lambda: graph,
    )

    assert result == 1
    assert output.call_args.args[0] == (
        "The workflow encountered an unexpected error. No details were displayed."
    )
    assert "do-not-display" not in str(output.call_args_list)


def test_cli_sanitizes_graph_invocation_exception_during_resume():
    interruption = SimpleNamespace(value={"questions": ["Which role?"]})
    graph = Mock()
    graph.invoke.side_effect = [
        {"__interrupt__": [interruption]},
        RuntimeError("ADZUNA_APP_KEY=do-not-display"),
    ]
    output = Mock()

    result = run_cli(
        "Find jobs",
        input_fn=Mock(return_value="Data analyst"),
        output_fn=output,
        graph_factory=lambda: graph,
    )

    assert result == 1
    assert graph.invoke.call_count == 2
    assert output.call_args_list[-1].args[0] == (
        "The workflow encountered an unexpected error. No details were displayed."
    )
    assert "do-not-display" not in str(output.call_args_list)


def _graph_for_state(state):
    graph = Mock()
    graph.invoke.return_value = state
    return graph
