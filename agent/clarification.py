"""Human-in-the-loop collection of answers to intake clarification questions."""

from agent.state import MAX_CLARIFICATION_QUESTIONS, AgentState
from langgraph.types import interrupt


def clarification_node(state: AgentState) -> AgentState:
    """Interrupt for missing answers and resume until every question is answered."""
    raw_questions = state.get("clarification_questions")
    if (
        not isinstance(raw_questions, list)
        or not raw_questions
        or len(raw_questions) > MAX_CLARIFICATION_QUESTIONS
        or any(not isinstance(question, str) or not question.strip() for question in raw_questions)
    ):
        return {
            "clarification_required": True,
            "clarification_complete": False,
            "workflow_status": "failed",
            "error": {
                "code": "invalid_clarification_questions",
                "message": "Valid clarification questions are required before requesting answers.",
                "retryable": False,
            },
        }

    questions = [question.strip() for question in raw_questions]
    answers: list[str | None] = [None] * len(questions)
    existing_answers = state.get("clarification_answers", [])
    if not isinstance(existing_answers, list):
        return {
            "clarification_required": True,
            "clarification_complete": False,
            "workflow_status": "failed",
            "error": {
                "code": "invalid_clarification_answers",
                "message": "Existing clarification answers must be a list.",
                "retryable": False,
            },
        }

    for index, answer in enumerate(existing_answers[: len(questions)]):
        if isinstance(answer, str) and answer.strip():
            answers[index] = answer.strip()

    validation_error: str | None = None
    retry_all_questions = False
    while True:
        pending_indices = [
            index for index, answer in enumerate(answers) if answer is None
        ]
        if retry_all_questions:
            pending_indices = list(range(len(questions)))
            retry_all_questions = False
        elif not pending_indices:
            return {
                "clarification_questions": questions,
                "clarification_answers": [answer for answer in answers if answer is not None],
                "clarification_required": False,
                "clarification_complete": True,
                "workflow_status": "planning",
            }

        response = interrupt(
            {
                "questions": [questions[index] for index in pending_indices],
                "answers_received": [
                    {"question": question, "answer": answer}
                    for question, answer in zip(questions, answers)
                    if answer is not None
                ],
                "validation_error": validation_error,
                "answer_format": {
                    "answers": "A list of non-empty strings, in the same order as questions."
                },
            }
        )

        if not isinstance(response, dict) or not isinstance(
            response.get("answers"), list
        ):
            validation_error = (
                "Submit an answers list containing one non-empty answer per question."
            )
            continue

        submitted_answers = response["answers"]
        validation_error = None
        if len(submitted_answers) != len(pending_indices):
            validation_error = (
                "Provide exactly one non-empty answer for each question shown."
            )

        for position, question_index in enumerate(pending_indices):
            if position >= len(submitted_answers):
                continue
            answer = submitted_answers[position]
            if not isinstance(answer, str) or not answer.strip():
                validation_error = (
                    "Each answer must be a non-empty string. Previously supplied answers were kept."
                )
                continue
            answers[question_index] = answer.strip()

        if validation_error is not None:
            if all(answer is not None for answer in answers):
                retry_all_questions = True
            continue
