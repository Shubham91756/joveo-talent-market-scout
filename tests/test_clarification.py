import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agent.clarification import clarification_node
from agent.state import AgentState

QUESTIONS = [
    "What job role or role category should I search for?",
    "Which city, region, or country should I search in?",
]


def make_graph():
    builder = StateGraph(AgentState)
    builder.add_node("clarify", clarification_node)
    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)
    return builder.compile(checkpointer=InMemorySaver())


def make_initial_state():
    return AgentState(
        original_user_request="Find jobs in an unspecified location.",
        clarification_required=True,
        clarification_questions=QUESTIONS,
        clarification_answers=[],
        clarification_complete=False,
        workflow_status="clarifying",
    )


@pytest.mark.parametrize(
    "malformed_answers",
    [None, {"answer": "Data analyst"}, "Data analyst"],
)
def test_malformed_existing_answers_return_controlled_error(malformed_answers):
    result = clarification_node(
        AgentState(
            clarification_questions=QUESTIONS,
            clarification_answers=malformed_answers,
            clarification_complete=False,
            workflow_status="clarifying",
        )
    )

    assert result["clarification_complete"] is False
    assert result["clarification_required"] is True
    assert result["workflow_status"] == "failed"
    assert result["error"] == {
        "code": "invalid_clarification_answers",
        "message": "Existing clarification answers must be a list.",
        "retryable": False,
    }


def test_graph_interrupts_and_resumes_on_the_same_thread():
    graph = make_graph()
    config = {"configurable": {"thread_id": "clarification-thread"}}

    paused = graph.invoke(make_initial_state(), config=config)

    assert "__interrupt__" in paused
    interrupt_value = paused["__interrupt__"][0].value
    assert interrupt_value["questions"] == QUESTIONS

    resumed = graph.invoke(
        Command(resume={"answers": ["Data analyst", "Toronto, Canada"]}),
        config=config,
    )

    assert resumed["clarification_questions"] == QUESTIONS
    assert resumed["clarification_answers"] == ["Data analyst", "Toronto, Canada"]
    assert resumed["clarification_required"] is False
    assert resumed["clarification_complete"] is True
    assert resumed["workflow_status"] == "planning"
    assert resumed["original_user_request"] == (
        "Find jobs in an unspecified location."
    )
    assert "validated_criteria" not in resumed


def test_blank_answer_reinterrupts_and_preserves_a_valid_partial_answer():
    graph = make_graph()
    config = {"configurable": {"thread_id": "partial-answers-thread"}}
    graph.invoke(make_initial_state(), config=config)

    paused_again = graph.invoke(
        Command(resume={"answers": ["Data analyst", "  "]}),
        config=config,
    )

    assert "__interrupt__" in paused_again
    assert paused_again.get("clarification_complete") is False
    retry_payload = paused_again["__interrupt__"][0].value
    assert retry_payload["questions"] == [QUESTIONS[1]]
    assert retry_payload["answers_received"] == [
        {"question": QUESTIONS[0], "answer": "Data analyst"}
    ]
    assert retry_payload["validation_error"]

    completed = graph.invoke(
        Command(resume={"answers": ["Toronto, Canada"]}),
        config=config,
    )

    assert completed["clarification_answers"] == ["Data analyst", "Toronto, Canada"]
    assert completed["clarification_complete"] is True
    assert completed["workflow_status"] == "planning"


def test_missing_answers_reinterrupt_without_marking_clarification_complete():
    graph = make_graph()
    config = {"configurable": {"thread_id": "missing-answers-thread"}}
    graph.invoke(make_initial_state(), config=config)

    paused_again = graph.invoke(
        Command(resume={"answers": None}),
        config=config,
    )

    assert "__interrupt__" in paused_again
    assert paused_again.get("clarification_complete") is False
    retry_payload = paused_again["__interrupt__"][0].value
    assert retry_payload["questions"] == QUESTIONS
    assert retry_payload["validation_error"]

    completed = graph.invoke(
        Command(resume={"answers": ["Data analyst", "Toronto, Canada"]}),
        config=config,
    )
    assert completed["clarification_complete"] is True
    assert completed["clarification_answers"] == ["Data analyst", "Toronto, Canada"]
