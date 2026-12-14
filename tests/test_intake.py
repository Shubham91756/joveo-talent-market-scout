import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.intake import intake_node
from agent.state import MAX_CLARIFICATION_QUESTIONS, AgentState


def test_intake_creates_criteria_for_clear_role_and_location():
    result = intake_node(
        {
            "original_user_request": (
                "Find software engineer jobs in Toronto, Canada."
            ),
        }
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "software engineer"
    assert criteria.location == "Toronto, Canada"
    assert criteria.country_code == "ca"
    assert criteria.seniority is None
    assert criteria.employment_type is None
    assert criteria.currency is None
    assert "remote_preference" not in criteria.model_fields_set
    assert result["clarification_required"] is False
    assert result["clarification_complete"] is True


@pytest.mark.parametrize(
    ("user_request", "expected_role", "expected_location", "expected_country"),
    [
        ("Data Analyst, Bangalore", "Data Analyst", "Bangalore", "in"),
        ("Data Analyst in Bangalore", "Data Analyst", "Bangalore", "in"),
        (
            "Find Data Analyst jobs in Bangalore, India.",
            "Data Analyst",
            "Bangalore, India",
            "in",
        ),
        (
            "Data Analyst, Toronto, Canada",
            "Data Analyst",
            "Toronto, Canada",
            "ca",
        ),
    ],
)
def test_intake_parses_comma_and_natural_role_location_requests(
    user_request,
    expected_role,
    expected_location,
    expected_country,
):
    result = intake_node({"original_user_request": user_request})

    criteria = result["validated_criteria"]
    assert criteria.role == expected_role
    assert criteria.location == expected_location
    assert criteria.country_code == expected_country
    assert result["clarification_required"] is False
    assert result["workflow_status"] == "planning"


@pytest.mark.parametrize(
    ("user_request", "expected_role", "expected_location"),
    [
        ("Data Analyst, Bangalore", "Data Analyst", "Bangalore"),
        ("Engineer, Texas", "Engineer", "Texas"),
        ("Data Analyst, Toronto, Canada", "Data Analyst", "Toronto, Canada"),
    ],
)
def test_comma_separated_location_is_not_appended_to_the_job_title(
    user_request,
    expected_role,
    expected_location,
):
    result = intake_node({"original_user_request": user_request})

    criteria = result["validated_criteria"]
    assert criteria.role == expected_role
    assert criteria.location == expected_location


def test_intake_asks_targeted_questions_for_generic_engineer_and_statewide_scope():
    result = intake_node({"original_user_request": "Engineer, Texas"})

    assert result["clarification_required"] is True
    assert len(result["clarification_questions"]) == 2
    assert "engineering specialty" in result["clarification_questions"][0].casefold()
    assert "software" in result["clarification_questions"][0].casefold()
    assert "specific city" in result["clarification_questions"][1].casefold()
    assert result["validated_criteria"].role == "Engineer"
    assert result["validated_criteria"].location == "Texas"
    assert result["validated_criteria"].country_code == "us"


def test_intake_preserves_explicit_optional_search_criteria():
    result = intake_node(
        {
            "original_user_request": (
                "Senior Data Analyst, Bangalore, remote, INR, annual, contract, "
                "keywords: SQL and Python"
            )
        }
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "Data Analyst"
    assert criteria.location == "Bangalore"
    assert criteria.seniority == "senior"
    assert criteria.remote_preference == "remote"
    assert criteria.currency == "INR"
    assert criteria.salary_period == "annual"
    assert criteria.employment_type == "contract"
    assert criteria.search_terms == ["SQL", "Python"]


@pytest.mark.parametrize(
    ("descriptor", "expected_preference"),
    [
        ("remote", "remote"),
        ("hybrid", "hybrid"),
        ("onsite", "onsite"),
        ("on-site", "onsite"),
    ],
)
def test_intake_extracts_explicit_work_preference(
    descriptor, expected_preference
):
    result = intake_node(
        {
            "original_user_request": (
                f"Find {descriptor} software engineer jobs in USA."
            ),
        }
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "software engineer"
    assert criteria.remote_preference == expected_preference


@pytest.mark.parametrize(
    (
        "user_request",
        "expected_role",
        "expected_location",
        "expected_country",
        "preference",
    ),
    [
        (
            "Find software engineer jobs in USA, preferably remote.",
            "software engineer",
            "USA",
            "us",
            "remote",
        ),
        (
            "Find data analyst jobs in Bangalore, India, hybrid.",
            "data analyst",
            "Bangalore, India",
            "in",
            "hybrid",
        ),
        (
            "Find Python developer jobs in London, UK, onsite.",
            "Python developer",
            "London, UK",
            "gb",
            "onsite",
        ),
    ],
)
def test_intake_extracts_trailing_work_preference(
    user_request, expected_role, expected_location, expected_country, preference
):
    result = intake_node({"original_user_request": user_request})

    criteria = result["validated_criteria"]
    assert criteria.role == expected_role
    assert criteria.location == expected_location
    assert criteria.country_code == expected_country
    assert criteria.remote_preference == preference


def test_intake_clarifies_conflicting_leading_and_trailing_preferences():
    result = intake_node(
        {
            "original_user_request": (
                "Find remote software engineer jobs in USA, onsite."
            ),
        }
    )

    assert result["clarification_required"] is True
    assert 1 <= len(result["clarification_questions"]) <= MAX_CLARIFICATION_QUESTIONS
    assert any(
        "conflicting work preferences" in question
        for question in result["clarification_questions"]
    )
    assert "validated_criteria" not in result


def test_intake_requests_missing_location():
    result = intake_node(
        {"original_user_request": "Find software engineer jobs."}
    )

    assert result["clarification_required"] is True
    assert result["clarification_questions"] == [
        "Which city, region, or country should I search in?"
    ]
    assert "validated_criteria" not in result


def test_intake_requests_missing_role():
    result = intake_node(
        {"original_user_request": "Find jobs in Toronto, Canada."}
    )

    assert result["clarification_required"] is True
    assert result["clarification_questions"] == [
        "What job role or role category should I search for?"
    ]
    assert "validated_criteria" not in result


def test_intake_does_not_invent_criteria_for_vague_role_and_location():
    result = intake_node(
        {"original_user_request": "Find a job somewhere."}
    )

    assert result["clarification_required"] is True
    assert len(result["clarification_questions"]) == 2
    assert "validated_criteria" not in result


def test_intake_returns_validation_error_for_blank_request():
    result = intake_node({"original_user_request": "   "})

    assert result["workflow_status"] == "failed"
    assert result["error"] == {
        "code": "invalid_request",
        "message": "Original user request must not be blank.",
        "retryable": False,
    }


def test_intake_returns_validation_error_for_missing_request():
    result = intake_node(AgentState())

    assert result["workflow_status"] == "failed"
    assert result["error"] == {
        "code": "invalid_request",
        "message": "Original user request is required.",
        "retryable": False,
    }


def test_intake_returns_validation_error_for_non_string_request():
    result = intake_node({"original_user_request": 42})

    assert result["workflow_status"] == "failed"
    assert result["error"] == {
        "code": "invalid_request",
        "message": "Original user request must be text.",
        "retryable": False,
    }


def test_intake_questions_stay_within_configured_limit():
    result = intake_node(
        {"original_user_request": "Find a job somewhere."}
    )

    assert 1 <= len(result["clarification_questions"]) <= MAX_CLARIFICATION_QUESTIONS


def test_intake_clarifies_unsupported_location_phrasing():
    result = intake_node(
        {"original_user_request": "Software engineer — Toronto, Canada."}
    )

    assert result["clarification_required"] is True
    assert 1 <= len(result["clarification_questions"]) <= MAX_CLARIFICATION_QUESTIONS
    assert "validated_criteria" not in result


def test_intake_asks_for_country_instead_of_guessing_for_city_only():
    result = intake_node(
        {"original_user_request": "Find product manager jobs in Toronto."}
    )

    assert result["clarification_required"] is True
    assert result["clarification_questions"] == [
        "Which country is this location in? Please provide its two-letter country code."
    ]
    assert "validated_criteria" not in result
