"""Resolve clarification answers into validated job-search criteria."""

import re
from typing import Literal

from pydantic import ValidationError

from agent.intake import (
    _VAGUE_LOCATIONS,
    _VAGUE_ROLES,
    _country_code_for,
    _extract_optional_criteria,
    _extract_request_parts,
    _is_ambiguous_state_location,
    _is_vague,
    _request_constraint_provenance,
)
from agent.state import MAX_CLARIFICATION_QUESTIONS, AgentState
from schemas import (
    ConstraintOrigin,
    JobSearchCriteria,
    JobSearchCriteriaProvenance,
)

CriteriaField = Literal["role", "location", "country_code", "remote_preference"]


def _failure(code: str, message: str) -> AgentState:
    return {
        "clarification_required": True,
        "clarification_complete": False,
        "workflow_status": "failed",
        "error": {
            "code": code,
            "message": message,
            "retryable": False,
        },
    }


def _field_for_question(question: str) -> CriteriaField | None:
    normalized = question.casefold()
    if "engineering specialty" in normalized:
        return "role"
    if "specific city within it" in normalized:
        return "location"
    if "conflicting work preferences" in normalized:
        return "remote_preference"
    if "two-letter country code" in normalized:
        return "country_code"
    if "job role" in normalized or "role category" in normalized:
        return "role"
    if "city, region, or country" in normalized:
        return "location"
    return None


def _location_for_scope_answer(
    current_location: str | None,
    answer: str,
) -> str | None:
    if current_location is None or not _is_ambiguous_state_location(current_location):
        return answer

    normalized_answer = " ".join(answer.casefold().split())
    if (
        "statewide" in normalized_answer
        or "whole state" in normalized_answer
        or "entire state" in normalized_answer
    ):
        return current_location

    city = answer.strip()
    city = re.sub(
        r"^(?:a\s+)?(?:specific\s+)?city\s*(?:is|:|-)?\s*",
        "",
        city,
        flags=re.IGNORECASE,
    ).strip()
    if not city or city.casefold() in {"specific city", "city"}:
        return None
    if current_location.casefold() in city.casefold():
        return city
    return f"{city}, {current_location}"


def _remote_preference_for(answer: str) -> str | None:
    normalized = answer.strip().casefold()
    if normalized == "on-site":
        normalized = "onsite"
    if normalized in {"remote", "hybrid", "onsite", "any"}:
        return normalized
    return None


def _base_criteria_values(
    state: AgentState,
) -> tuple[dict[str, object] | None, AgentState | None]:
    existing_criteria = state.get("validated_criteria")
    if existing_criteria is not None:
        if not isinstance(existing_criteria, JobSearchCriteria):
            return None, _failure(
                "invalid_existing_criteria",
                "Existing validated criteria are not a valid JobSearchCriteria model.",
            )
        return existing_criteria.model_dump(mode="python"), None

    original_request = state.get("original_user_request")
    if not isinstance(original_request, str) or not original_request.strip():
        return None, _failure(
            "invalid_original_request",
            "The original request is required to preserve established search details.",
        )

    request_for_parsing, optional = _extract_optional_criteria(original_request)
    role, location, work_preference, preferences_conflict = _extract_request_parts(
        request_for_parsing
    )
    criteria_values: dict[str, object] = {}
    country_code = None
    if role is not None and not _is_vague(role, _VAGUE_ROLES):
        criteria_values["role"] = role
    if location is not None and not _is_vague(location, _VAGUE_LOCATIONS):
        criteria_values["location"] = location
        country_code = _country_code_for(location)
        if country_code is not None:
            criteria_values["country_code"] = country_code
    if work_preference is not None and not preferences_conflict:
        criteria_values["remote_preference"] = work_preference
    criteria_values.update(optional)
    provenance = _request_constraint_provenance(
        request_for_parsing,
        role,
        location,
        work_preference,
        preferences_conflict,
        country_code,
        optional,
    )
    criteria_values["constraint_provenance"] = provenance.model_dump(mode="python")
    return criteria_values, None


def criteria_resolution_node(state: AgentState) -> AgentState:
    """Apply only answered clarification fields and validate the resulting model."""
    raw_questions = state.get("clarification_questions")
    raw_answers = state.get("clarification_answers")
    if (
        not isinstance(raw_questions, list)
        or not raw_questions
        or len(raw_questions) > MAX_CLARIFICATION_QUESTIONS
        or any(not isinstance(question, str) or not question.strip() for question in raw_questions)
    ):
        return _failure(
            "invalid_clarification_questions",
            "Valid clarification questions are required to resolve search criteria.",
        )
    if not isinstance(raw_answers, list) or len(raw_answers) != len(raw_questions):
        return _failure(
            "incomplete_clarification_answers",
            "A non-empty answer is required for every clarification question.",
        )
    if any(not isinstance(answer, str) or not answer.strip() for answer in raw_answers):
        return _failure(
            "incomplete_clarification_answers",
            "A non-empty answer is required for every clarification question.",
        )

    criteria_values, error = _base_criteria_values(state)
    if error is not None:
        return error
    assert criteria_values is not None
    try:
        provenance = JobSearchCriteriaProvenance.model_validate(
            criteria_values.get("constraint_provenance", {})
        )
    except ValidationError:
        return _failure(
            "invalid_search_criteria_provenance",
            "The existing search-criteria provenance is invalid.",
        )

    requested_fields: set[CriteriaField] = set()
    for question, answer in zip(raw_questions, raw_answers):
        field = _field_for_question(question)
        if field is None:
            return _failure(
                "unsupported_clarification_question",
                "A clarification question could not be matched to a supported search field.",
            )
        if field in requested_fields:
            return _failure(
                "duplicate_clarification_question",
                "Each clarification question must request a distinct search field.",
            )
        requested_fields.add(field)
        answer = answer.strip()

        if field == "role":
            if _is_vague(answer, _VAGUE_ROLES):
                return _failure(
                    "unusable_clarification_answer",
                    "The role answer must identify a job role or role category.",
                )
            if "engineering specialty" in question.casefold() and not re.search(
                r"\bengineer(?:ing)?\b",
                answer,
                re.IGNORECASE,
            ):
                answer = f"{answer} engineer"
            criteria_values["role"] = answer
            provenance.role = ConstraintOrigin.USER_EXPLICIT
        elif field == "location":
            if _is_vague(answer, _VAGUE_LOCATIONS):
                return _failure(
                    "unusable_clarification_answer",
                    "The location answer must identify a search location.",
                )
            current_location = criteria_values.get("location")
            resolved_location = _location_for_scope_answer(
                current_location if isinstance(current_location, str) else None,
                answer,
            )
            if resolved_location is None:
                return _failure(
                    "unusable_clarification_answer",
                    "A specific city name is required when choosing a city search.",
                )
            criteria_values["location"] = resolved_location
            provenance.location = ConstraintOrigin.USER_EXPLICIT
            answer_country_code = _country_code_for(resolved_location)
            if answer_country_code is not None:
                criteria_values["country_code"] = answer_country_code
                provenance.country_code = ConstraintOrigin.DERIVED
        elif field == "country_code":
            answer_country_code = _country_code_for(answer)
            if answer_country_code is None:
                return _failure(
                    "unusable_country_answer",
                    "The country answer must be a supported country name or two-letter code.",
                )
            criteria_values["country_code"] = answer_country_code
            provenance.country_code = ConstraintOrigin.USER_EXPLICIT
        else:
            remote_preference = _remote_preference_for(answer)
            if remote_preference is None:
                return _failure(
                    "unusable_clarification_answer",
                    "The work preference must be remote, hybrid, onsite, or any.",
                )
            criteria_values["remote_preference"] = remote_preference
            provenance.remote_preference = ConstraintOrigin.USER_EXPLICIT

    role = criteria_values.get("role")
    location = criteria_values.get("location")
    country_code = criteria_values.get("country_code")
    if (
        not isinstance(role, str)
        or _is_vague(role, _VAGUE_ROLES)
        or not isinstance(location, str)
        or _is_vague(location, _VAGUE_LOCATIONS)
        or not isinstance(country_code, str)
    ):
        return _failure(
            "incomplete_search_criteria",
            "The clarification answers did not provide a role, location, and country.",
        )

    criteria_values["constraint_provenance"] = provenance.model_dump(mode="python")
    try:
        criteria = JobSearchCriteria.model_validate(criteria_values)
    except ValidationError:
        return _failure(
            "invalid_search_criteria",
            "The resolved job-search criteria did not pass schema validation.",
        )

    return {
        "validated_criteria": criteria,
        "clarification_required": False,
        "clarification_complete": True,
        "workflow_status": "planning",
    }
