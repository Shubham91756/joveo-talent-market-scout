import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.criteria_resolution import criteria_resolution_node
from agent.intake import intake_node
from agent.state import AgentState
from schemas import JobSearchCriteria

ROLE_QUESTION = "What job role or role category should I search for?"
LOCATION_QUESTION = "Which city, region, or country should I search in?"
COUNTRY_QUESTION = (
    "Which country is this location in? Please provide its two-letter country code."
)


def resolve(request, questions, answers, criteria=None):
    state = AgentState(
        original_user_request=request,
        clarification_required=True,
        clarification_questions=questions,
        clarification_answers=answers,
        clarification_complete=True,
        workflow_status="clarifying",
    )
    if criteria is not None:
        state["validated_criteria"] = criteria
    return criteria_resolution_node(state)


def test_resolves_a_missing_role():
    result = resolve(
        "Find jobs in Toronto, Canada.",
        [ROLE_QUESTION],
        ["Data analyst"],
    )

    assert result["validated_criteria"].role == "Data analyst"
    assert result["validated_criteria"].location == "Toronto, Canada"
    assert result["validated_criteria"].country_code == "ca"
    assert result["workflow_status"] == "planning"


def test_resolves_a_missing_location():
    result = resolve(
        "Find data analyst jobs.",
        [LOCATION_QUESTION],
        ["Bangalore, India"],
    )

    assert result["validated_criteria"].role == "data analyst"
    assert result["validated_criteria"].location == "Bangalore, India"
    assert result["validated_criteria"].country_code == "in"


def test_resolves_missing_role_and_location_from_indexed_answers():
    result = resolve(
        "Find jobs.",
        [ROLE_QUESTION, LOCATION_QUESTION],
        ["Product manager", "London, UK"],
    )

    assert result["validated_criteria"].role == "Product manager"
    assert result["validated_criteria"].location == "London, UK"
    assert result["validated_criteria"].country_code == "gb"


def test_resolves_engineering_specialty_and_texas_scope_without_losing_location():
    request = "Engineer, Texas"
    intake = intake_node({"original_user_request": request})
    result = criteria_resolution_node(
        AgentState(
            original_user_request=request,
            clarification_questions=intake["clarification_questions"],
            clarification_answers=["Software", "Statewide"],
            validated_criteria=intake["validated_criteria"],
            clarification_complete=True,
            workflow_status="clarifying",
        )
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "Software engineer"
    assert criteria.location == "Texas"
    assert criteria.country_code == "us"
    assert result["workflow_status"] == "planning"


def test_engineering_clarification_preserves_other_explicit_criteria():
    request = (
        "Senior Engineer, Texas, remote, INR, annual, contract, "
        "keywords: SQL and Python"
    )
    intake = intake_node({"original_user_request": request})
    result = criteria_resolution_node(
        AgentState(
            original_user_request=request,
            clarification_questions=intake["clarification_questions"],
            clarification_answers=["Software", "Statewide"],
            validated_criteria=intake["validated_criteria"],
            clarification_complete=True,
            workflow_status="clarifying",
        )
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "Software engineer"
    assert criteria.location == "Texas"
    assert criteria.seniority == "senior"
    assert criteria.remote_preference == "remote"
    assert criteria.currency == "INR"
    assert criteria.salary_period == "annual"
    assert criteria.employment_type == "contract"
    assert criteria.search_terms == ["SQL", "Python"]


def test_location_scope_answer_can_narrow_state_to_a_city():
    request = "Engineer, Texas"
    intake = intake_node({"original_user_request": request})
    result = criteria_resolution_node(
        AgentState(
            original_user_request=request,
            clarification_questions=intake["clarification_questions"],
            clarification_answers=["Mechanical Engineer", "Austin"],
            validated_criteria=intake["validated_criteria"],
            clarification_complete=True,
            workflow_status="clarifying",
        )
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "Mechanical Engineer"
    assert criteria.location == "Austin, Texas"
    assert criteria.country_code == "us"


def test_existing_valid_criteria_are_preserved_when_resolving_a_field():
    criteria = JobSearchCriteria(
        role="Existing analyst",
        location="Toronto, Canada",
        country_code="ca",
        seniority="senior",
        employment_type="contract",
        remote_preference="hybrid",
        currency="CAD",
        search_terms=["SQL"],
    )

    result = resolve(
        "Find jobs in Toronto, Canada.",
        [ROLE_QUESTION],
        ["Data analyst"],
        criteria=criteria,
    )

    resolved = result["validated_criteria"]
    assert resolved.role == "Data analyst"
    assert resolved.location == criteria.location
    assert resolved.country_code == criteria.country_code
    assert resolved.seniority == criteria.seniority
    assert resolved.employment_type == criteria.employment_type
    assert resolved.remote_preference == criteria.remote_preference
    assert resolved.currency == criteria.currency
    assert resolved.search_terms == criteria.search_terms


@pytest.mark.parametrize(
    ("answer", "expected_error_code"),
    [
        ("  ", "incomplete_clarification_answers"),
        ("jobs", "unusable_clarification_answer"),
    ],
)
def test_blank_or_unusable_role_answer_fails_safely(answer, expected_error_code):
    result = resolve(
        "Find jobs in Toronto, Canada.",
        [ROLE_QUESTION],
        [answer],
    )

    assert result["workflow_status"] == "failed"
    assert result["error"]["code"] == expected_error_code
    assert result["error"]["retryable"] is False
    assert "validated_criteria" not in result


def test_unsupported_country_answer_fails_safely():
    result = resolve(
        "Find data analyst jobs in Toronto.",
        [COUNTRY_QUESTION],
        ["Atlantis"],
    )

    assert result["workflow_status"] == "failed"
    assert result["error"]["code"] == "unusable_country_answer"
    assert result["error"]["retryable"] is False
    assert "validated_criteria" not in result


def test_incomplete_answer_list_fails_safely():
    result = resolve(
        "Find jobs.",
        [ROLE_QUESTION, LOCATION_QUESTION],
        ["Product manager"],
    )

    assert result["workflow_status"] == "failed"
    assert result["error"]["code"] == "incomplete_clarification_answers"
    assert "validated_criteria" not in result
