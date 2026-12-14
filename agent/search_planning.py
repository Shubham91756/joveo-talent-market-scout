"""Deterministic planning from validated job-search criteria."""

from datetime import date, timedelta

from pydantic import ValidationError

from agent.state import AgentState
from agent.title_expansion import expand_job_titles
from schemas import (
    ConstraintOrigin,
    JobSearchCriteria,
    MAX_TARGET_POSTINGS,
    SearchPlan,
    SearchPlanProvenance,
)

DEFAULT_TARGET_POSTINGS = 100


def _current_date() -> date:
    return date.today()


def _failure(code: str, message: str) -> AgentState:
    return {
        "workflow_status": "failed",
        "error": {
            "code": code,
            "message": message,
            "retryable": False,
        },
    }


def _title_variants_with_origins(
    role: str,
    expanded_titles: list[str],
    role_origin: ConstraintOrigin,
) -> tuple[list[str], list[ConstraintOrigin]]:
    original_key = " ".join(role.split()).casefold()
    title_variants: list[str] = []
    title_origins: list[ConstraintOrigin] = []
    seen_titles: set[str] = set()
    original_found = False

    for title in expanded_titles:
        if not isinstance(title, str):
            continue
        title_key = " ".join(title.split()).casefold()
        if not title_key or title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        if title_key == original_key:
            title_variants.append(role)
            title_origins.append(role_origin)
            original_found = True
        else:
            title_variants.append(title)
            title_origins.append(ConstraintOrigin.PLANNER_SUGGESTION)

    if not original_found:
        title_variants.insert(0, role)
        title_origins.insert(0, role_origin)
    return title_variants, title_origins


def search_planning_node(state: AgentState) -> AgentState:
    """Build and validate a deterministic search plan from validated criteria."""
    raw_criteria = state.get("validated_criteria")
    if raw_criteria is None:
        return _failure(
            "missing_validated_criteria",
            "Validated job-search criteria are required before search planning.",
        )
    if not isinstance(raw_criteria, JobSearchCriteria):
        return _failure(
            "invalid_validated_criteria",
            "Search planning requires a valid JobSearchCriteria model.",
        )

    try:
        criteria = JobSearchCriteria.model_validate(
            raw_criteria.model_dump(mode="python")
        )
    except (ValidationError, TypeError, ValueError):
        return _failure(
            "invalid_validated_criteria",
            "Search planning requires a valid JobSearchCriteria model.",
        )

    expanded_titles, title_expansion_warning = expand_job_titles(criteria.role)
    title_variants, title_origins = _title_variants_with_origins(
        criteria.role,
        expanded_titles,
        criteria.constraint_provenance.role,
    )
    current_date = _current_date()
    plan_data = {
        "title_variants": title_variants,
        "location": criteria.location,
        "country_code": criteria.country_code,
        "date_from": current_date - timedelta(days=30),
        "date_to": current_date,
        "target_postings": min(DEFAULT_TARGET_POSTINGS, MAX_TARGET_POSTINGS),
        "search_terms": criteria.search_terms,
        "provenance": SearchPlanProvenance(
            title_variants=title_origins,
            location=criteria.constraint_provenance.location,
            country_code=criteria.constraint_provenance.country_code,
            date_from=ConstraintOrigin.PLANNER_DEFAULT,
            date_to=ConstraintOrigin.PLANNER_DEFAULT,
            target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            search_terms=criteria.constraint_provenance.search_terms,
        ),
    }
    try:
        search_plan = SearchPlan.model_validate(plan_data)
    except ValidationError:
        return _failure(
            "invalid_search_plan",
            "The generated search plan did not pass schema validation.",
        )

    result: AgentState = {
        "search_plan": search_plan,
        "workflow_status": "search_planned",
    }
    if title_expansion_warning is not None:
        result["search_warnings"] = [title_expansion_warning]
    return result
