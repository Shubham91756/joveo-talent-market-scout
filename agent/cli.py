"""Command-line entry point for the Talent Market Scout workflow."""

import argparse
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol
from uuid import uuid4

from langgraph.types import Command

from agent.graph import create_graph
from agent.state import AgentState

InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], object]
_UNEXPECTED_WORKFLOW_ERROR = (
    "The workflow encountered an unexpected error. No details were displayed."
)


class WorkflowGraph(Protocol):
    def invoke(
        self,
        input: AgentState | Command,
        config: Mapping[str, object],
    ) -> Mapping[str, object]: ...


def _invoke_graph(
    graph: WorkflowGraph,
    graph_input: AgentState | Command,
    config: Mapping[str, object],
) -> Mapping[str, object] | None:
    try:
        return graph.invoke(graph_input, config=config)
    except Exception:
        return None


def _interrupted_questions(state: Mapping[str, object]) -> list[str] | None:
    interruptions = state.get("__interrupt__")
    if not interruptions:
        return []
    if not isinstance(interruptions, (list, tuple)):
        return None

    questions: list[str] = []
    for interruption in interruptions:
        value = getattr(interruption, "value", None)
        if not isinstance(value, dict):
            return None
        pending = value.get("questions")
        if not isinstance(pending, list) or not pending:
            return None
        for question in pending:
            if not isinstance(question, str) or not question.strip():
                return None
            questions.append(question.strip())
    return questions


def _display_outcome(state: Mapping[str, object], output_fn: OutputFunction) -> int:
    markdown = state.get("markdown_output")
    if isinstance(markdown, str) and markdown.strip():
        output_fn(markdown)
        return 0

    search_status = state.get("search_status")
    postings = state.get("postings")
    posting_count = len(postings) if isinstance(postings, list) else 0

    if search_status == "disabled":
        output_fn(
            "Search was not run because live Adzuna search is disabled by default. "
            "No market brief was generated."
        )
        if posting_count:
            output_fn(
                f"{posting_count} posting(s) from earlier attempts were retained, "
                "but no market brief was generated."
            )
        return 0

    if search_status == "failed":
        output_fn(
            "The job search failed. No market brief was generated."
        )
        if posting_count:
            output_fn(
                f"{posting_count} posting(s) from earlier attempts were retained."
            )
        return 1

    if search_status == "completed" and posting_count == 0:
        output_fn(
            "The search completed with zero postings. No market brief was generated."
        )
        return 0

    output_fn("The workflow could not produce a market brief.")
    return 1


def run_cli(
    request: str | None = None,
    *,
    input_fn: InputFunction | None = None,
    output_fn: OutputFunction = print,
    graph_factory: Callable[[], WorkflowGraph] = create_graph,
    thread_id: str | None = None,
) -> int:
    """Run one graph workflow and collect answers for any clarification interrupts."""
    read_input = input if input_fn is None else input_fn
    user_request = request
    if user_request is None:
        try:
            user_request = read_input("Job-market request: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("Input ended before the workflow could start.")
            return 1
    if not user_request.strip():
        output_fn("Please provide a non-empty job-market request.")
        return 2

    try:
        graph = graph_factory()
    except Exception:
        output_fn(_UNEXPECTED_WORKFLOW_ERROR)
        return 1

    config = {
        "configurable": {
            "thread_id": thread_id or str(uuid4()),
        }
    }

    state = _invoke_graph(
        graph,
        {"original_user_request": user_request},
        config,
    )
    if state is None:
        output_fn(_UNEXPECTED_WORKFLOW_ERROR)
        return 1

    while True:
        questions = _interrupted_questions(state)
        if questions is None:
            output_fn(
                "The workflow requested clarification in an unsupported format."
            )
            return 1
        if not questions:
            break

        answers: list[str] = []
        try:
            for index, question in enumerate(questions, start=1):
                output_fn(f"Clarification {index}/{len(questions)}: {question}")
                answers.append(read_input("Your answer: "))
        except (EOFError, KeyboardInterrupt):
            output_fn("Input ended before clarification was complete.")
            return 1

        resumed_state = _invoke_graph(
            graph,
            Command(resume={"answers": answers}),
            config,
        )
        if resumed_state is None:
            output_fn(_UNEXPECTED_WORKFLOW_ERROR)
            return 1
        state = resumed_state

    return _display_outcome(state, output_fn)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI, optionally taking the request as a positional argument."""
    parser = argparse.ArgumentParser(
        description="Generate an evidence-based job-market brief."
    )
    parser.add_argument(
        "request",
        nargs="?",
        help="Natural-language job-market request; prompted for if omitted.",
    )
    arguments = parser.parse_args(argv)
    return run_cli(arguments.request)


if __name__ == "__main__":
    raise SystemExit(main())
