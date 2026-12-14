import sys
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent.search_planning as search_planning
from agent.criteria_resolution import criteria_resolution_node
from agent.intake import intake_node
from agent.search_planning import search_planning_node
from schemas import (
    ConstraintOrigin,
    JobSearchCriteria,
    JobSearchCriteriaProvenance,
    SearchPlan,
    SearchPlanProvenance,
)


def test_criteria_without_source_metadata_remains_unknown():
    criteria = JobSearchCriteria(
        role="Data analyst",
        location="Toronto, Canada",
        country_code="ca",
        search_terms=["SQL"],
    )

    assert criteria.constraint_provenance.role is ConstraintOrigin.UNKNOWN
    assert criteria.constraint_provenance.location is ConstraintOrigin.UNKNOWN
    assert criteria.constraint_provenance.country_code is ConstraintOrigin.UNKNOWN
    assert criteria.constraint_provenance.search_terms == [ConstraintOrigin.UNKNOWN]


def test_intake_records_user_and_derived_constraint_origins():
    criteria = intake_node(
        {
            "original_user_request": (
                "Find remote software engineer jobs in Toronto, Canada."
            )
        }
    )["validated_criteria"]

    provenance = criteria.constraint_provenance
    assert provenance.role is ConstraintOrigin.USER_EXPLICIT
    assert provenance.location is ConstraintOrigin.USER_EXPLICIT
    assert provenance.country_code is ConstraintOrigin.DERIVED
    assert provenance.remote_preference is ConstraintOrigin.USER_EXPLICIT


def test_clarification_records_answered_fields_as_explicit():
    result = criteria_resolution_node(
        {
            "original_user_request": "Find jobs in Toronto, Canada.",
            "clarification_questions": [
                "What job role or role category should I search for?"
            ],
            "clarification_answers": ["Data analyst"],
        }
    )

    provenance = result["validated_criteria"].constraint_provenance
    assert provenance.role is ConstraintOrigin.USER_EXPLICIT
    assert provenance.location is ConstraintOrigin.USER_EXPLICIT
    assert provenance.country_code is ConstraintOrigin.DERIVED


def test_planner_marks_defaults_and_suggestions_without_inference(monkeypatch):
    monkeypatch.setattr(search_planning, "_current_date", lambda: date(2026, 12, 13))
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: ([role, "Business Data Analyst"], None),
    )
    criteria = intake_node(
        {"original_user_request": "Find Data analyst jobs in Toronto, Canada."}
    )["validated_criteria"]

    plan = search_planning_node({"validated_criteria": criteria})["search_plan"]

    assert plan.provenance.title_variants == [
        ConstraintOrigin.USER_EXPLICIT,
        ConstraintOrigin.PLANNER_SUGGESTION,
    ]
    assert plan.provenance.location is ConstraintOrigin.USER_EXPLICIT
    assert plan.provenance.country_code is ConstraintOrigin.DERIVED
    assert plan.provenance.date_from is ConstraintOrigin.PLANNER_DEFAULT
    assert plan.provenance.date_to is ConstraintOrigin.PLANNER_DEFAULT
    assert plan.provenance.target_postings is ConstraintOrigin.PLANNER_DEFAULT


@pytest.mark.parametrize(
    ("expanded_titles", "expected_titles", "expected_origins"),
    [
        (
            ["Business Data Analyst", "Data analyst"],
            ["Business Data Analyst", "Data analyst"],
            [
                ConstraintOrigin.PLANNER_SUGGESTION,
                ConstraintOrigin.USER_EXPLICIT,
            ],
        ),
        (
            ["Business Data Analyst"],
            ["Data analyst", "Business Data Analyst"],
            [
                ConstraintOrigin.USER_EXPLICIT,
                ConstraintOrigin.PLANNER_SUGGESTION,
            ],
        ),
        (
            ["Data analyst", " DATA ANALYST ", "Business Data Analyst"],
            ["Data analyst", "Business Data Analyst"],
            [
                ConstraintOrigin.USER_EXPLICIT,
                ConstraintOrigin.PLANNER_SUGGESTION,
            ],
        ),
    ],
    ids=["reordered-original", "missing-original", "duplicate-original"],
)
def test_planner_identifies_original_title_before_assigning_origin(
    monkeypatch, expanded_titles, expected_titles, expected_origins
):
    monkeypatch.setattr(
        search_planning,
        "expand_job_titles",
        lambda role: (expanded_titles, None),
    )
    criteria = JobSearchCriteria(
        role="Data analyst",
        location="Toronto",
        country_code="ca",
        constraint_provenance={
            "role": ConstraintOrigin.USER_EXPLICIT,
        },
    )

    plan = search_planning_node({"validated_criteria": criteria})["search_plan"]

    assert plan.title_variants == expected_titles
    assert plan.provenance.title_variants == expected_origins


def test_partial_criteria_provenance_defaults_omitted_origins_to_unknown():
    criteria = JobSearchCriteria(
        role="Data analyst",
        location="Toronto",
        country_code="ca",
        search_terms=["SQL"],
        constraint_provenance={
            "role": ConstraintOrigin.USER_EXPLICIT,
        },
    )

    assert criteria.constraint_provenance.role is ConstraintOrigin.USER_EXPLICIT
    assert criteria.constraint_provenance.location is ConstraintOrigin.UNKNOWN
    assert criteria.constraint_provenance.country_code is ConstraintOrigin.UNKNOWN
    assert criteria.constraint_provenance.search_terms == [ConstraintOrigin.UNKNOWN]


def test_partial_criteria_provenance_model_fills_omitted_term_origins():
    criteria = JobSearchCriteria(
        role="Data analyst",
        location="Toronto",
        country_code="ca",
        search_terms=["SQL"],
        constraint_provenance=JobSearchCriteriaProvenance(
            role=ConstraintOrigin.USER_EXPLICIT,
        ),
    )

    assert criteria.constraint_provenance.search_terms == [ConstraintOrigin.UNKNOWN]


def test_criteria_rejects_explicitly_misaligned_term_origins():
    with pytest.raises(ValidationError, match="align with search_terms"):
        JobSearchCriteria(
            role="Data analyst",
            location="Toronto",
            country_code="ca",
            search_terms=["SQL"],
            constraint_provenance={
                "search_terms": [],
            },
        )


def test_partial_search_plan_provenance_defaults_omitted_origins_to_unknown():
    plan = SearchPlan(
        title_variants=["Data analyst", "Business Data Analyst"],
        location="Toronto",
        country_code="ca",
        target_postings=100,
        search_terms=["SQL"],
        provenance=SearchPlanProvenance(
            location=ConstraintOrigin.USER_EXPLICIT,
        ),
    )

    assert plan.provenance.title_variants == [
        ConstraintOrigin.UNKNOWN,
        ConstraintOrigin.UNKNOWN,
    ]
    assert plan.provenance.location is ConstraintOrigin.USER_EXPLICIT
    assert plan.provenance.country_code is ConstraintOrigin.UNKNOWN
    assert plan.provenance.search_terms == [ConstraintOrigin.UNKNOWN]


def test_planner_preserves_explicit_search_term_provenance():
    criteria = JobSearchCriteria(
        role="Data analyst",
        location="Toronto",
        country_code="ca",
        search_terms=["SQL"],
        constraint_provenance=JobSearchCriteriaProvenance(
            role=ConstraintOrigin.USER_EXPLICIT,
            location=ConstraintOrigin.USER_EXPLICIT,
            country_code=ConstraintOrigin.USER_EXPLICIT,
            search_terms=[ConstraintOrigin.USER_EXPLICIT],
        ),
    )

    plan = search_planning_node({"validated_criteria": criteria})["search_plan"]

    assert plan.search_terms == ["SQL"]
    assert plan.provenance.search_terms == [ConstraintOrigin.USER_EXPLICIT]


def test_search_term_normalization_merges_origins_by_precedence():
    plan = SearchPlan(
        title_variants=["Data analyst"],
        location="Toronto",
        country_code="ca",
        target_postings=100,
        search_terms=[" Python ", "python", "SQL   developer"],
        provenance={
            "search_terms": [
                ConstraintOrigin.USER_EXPLICIT,
                ConstraintOrigin.PLANNER_SUGGESTION,
                ConstraintOrigin.DERIVED,
            ]
        },
    )

    assert plan.search_terms == ["Python", "SQL developer"]
    assert plan.provenance.search_terms == [
        ConstraintOrigin.USER_EXPLICIT,
        ConstraintOrigin.DERIVED,
    ]


@pytest.mark.parametrize(
    "origins",
    [
        [
            ConstraintOrigin.PLANNER_SUGGESTION,
            ConstraintOrigin.USER_EXPLICIT,
        ],
        [
            ConstraintOrigin.USER_EXPLICIT,
            ConstraintOrigin.PLANNER_SUGGESTION,
        ],
    ],
    ids=["suggestion-before-explicit", "explicit-before-suggestion"],
)
def test_duplicate_term_merges_user_explicit_over_planner_suggestion(origins):
    plan = SearchPlan(
        title_variants=["Data analyst"],
        location="Toronto",
        country_code="ca",
        target_postings=100,
        search_terms=["Python", " python "],
        provenance={"search_terms": origins},
    )

    assert plan.search_terms == ["Python"]
    assert plan.provenance.search_terms == [ConstraintOrigin.USER_EXPLICIT]


def test_three_duplicate_terms_merge_to_highest_precedence_origin():
    plan = SearchPlan(
        title_variants=["Data analyst"],
        location="Toronto",
        country_code="ca",
        target_postings=100,
        search_terms=["SQL", " sql ", "SQL"],
        provenance={
            "search_terms": [
                ConstraintOrigin.PLANNER_SUGGESTION,
                ConstraintOrigin.PLANNER_DEFAULT,
                ConstraintOrigin.DERIVED,
            ]
        },
    )

    assert plan.search_terms == ["SQL"]
    assert plan.provenance.search_terms == [ConstraintOrigin.DERIVED]


def test_search_plan_rejects_misaligned_origins_before_normalization():
    with pytest.raises(ValidationError, match="align with input search_terms"):
        SearchPlan(
            title_variants=["Data analyst"],
            location="Toronto",
            country_code="ca",
            target_postings=100,
            search_terms=["Python", "python"],
            provenance={
                "search_terms": [ConstraintOrigin.USER_EXPLICIT],
            },
        )


@pytest.mark.parametrize(
    ("user_request", "expected_role_origin", "expected_location_origin"),
    [
        (
            "Data analyst jobs in Toronto, Canada.",
            ConstraintOrigin.UNKNOWN,
            ConstraintOrigin.UNKNOWN,
        ),
        (
            "Find jobs for data analyst in Toronto, Canada.",
            ConstraintOrigin.UNKNOWN,
            ConstraintOrigin.USER_EXPLICIT,
        ),
        (
            "Find data analyst jobs in downtown in Toronto, Canada.",
            ConstraintOrigin.UNKNOWN,
            ConstraintOrigin.UNKNOWN,
        ),
    ],
    ids=[
        "missing-explicit-request",
        "ambiguous-role-phrase",
        "multiple-location-markers",
    ],
)
def test_ambiguous_request_extraction_does_not_claim_user_explicit_origins(
    user_request, expected_role_origin, expected_location_origin
):
    criteria = intake_node(
        {"original_user_request": user_request}
    )["validated_criteria"]

    assert criteria.constraint_provenance.role is expected_role_origin
    assert criteria.constraint_provenance.location is expected_location_origin
    if expected_location_origin is ConstraintOrigin.UNKNOWN:
        assert criteria.constraint_provenance.country_code is ConstraintOrigin.UNKNOWN


def test_ambiguous_remote_phrase_is_not_marked_user_explicit():
    criteria = intake_node(
        {
            "original_user_request": (
                "Data analyst jobs in Toronto, Canada, remote."
            )
        }
    )["validated_criteria"]

    assert criteria.remote_preference == "remote"
    assert (
        criteria.constraint_provenance.remote_preference
        is ConstraintOrigin.UNKNOWN
    )


def test_clarification_marks_role_explicit_and_preserves_unrelated_provenance():
    original_request = "Find jobs for data analyst in Toronto, Canada."
    unresolved_criteria = intake_node(
        {"original_user_request": original_request}
    )["validated_criteria"]
    original_provenance = (
        unresolved_criteria.constraint_provenance.model_copy(deep=True)
    )
    assert (
        unresolved_criteria.constraint_provenance.role
        is ConstraintOrigin.UNKNOWN
    )

    result = criteria_resolution_node(
        {
            "original_user_request": original_request,
            "validated_criteria": unresolved_criteria,
            "clarification_questions": [
                "What job role or role category should I search for?"
            ],
            "clarification_answers": ["Product manager"],
        }
    )

    criteria = result["validated_criteria"]
    assert criteria.role == "Product manager"
    assert criteria.constraint_provenance.role is ConstraintOrigin.USER_EXPLICIT
    for field_name in (
        "location",
        "country_code",
        "seniority",
        "employment_type",
        "remote_preference",
        "currency",
        "search_terms",
    ):
        assert getattr(criteria.constraint_provenance, field_name) == getattr(
            original_provenance, field_name
        )


def test_search_plan_round_trips_provenance_through_json():
    plan = SearchPlan(
        title_variants=["Data analyst", "Business Data Analyst"],
        location="Toronto",
        country_code="ca",
        date_from=date(2026, 1, 1),
        date_to=date(2026, 1, 31),
        target_postings=100,
        search_terms=["SQL"],
        provenance=SearchPlanProvenance(
            title_variants=[
                ConstraintOrigin.USER_EXPLICIT,
                ConstraintOrigin.PLANNER_SUGGESTION,
            ],
            location=ConstraintOrigin.USER_EXPLICIT,
            country_code=ConstraintOrigin.DERIVED,
            date_from=ConstraintOrigin.USER_EXPLICIT,
            date_to=ConstraintOrigin.USER_EXPLICIT,
            target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            search_terms=[ConstraintOrigin.USER_EXPLICIT],
        ),
    )

    restored = SearchPlan.model_validate_json(plan.model_dump_json())

    assert restored == plan
    assert '"user_explicit"' in plan.model_dump_json()
    assert '"planner_suggestion"' in plan.model_dump_json()


def test_search_plan_without_provenance_marks_values_unknown():
    plan = SearchPlan(
        title_variants=["Data analyst"],
        location="Toronto",
        country_code="ca",
        date_from=date(2026, 1, 1),
        date_to=date(2026, 1, 31),
        target_postings=100,
        search_terms=["SQL"],
    )

    assert plan.provenance.title_variants == [ConstraintOrigin.UNKNOWN]
    assert plan.provenance.location is ConstraintOrigin.UNKNOWN
    assert plan.provenance.date_from is ConstraintOrigin.UNKNOWN
    assert plan.provenance.target_postings is ConstraintOrigin.UNKNOWN
    assert plan.provenance.search_terms == [ConstraintOrigin.UNKNOWN]


def test_search_plan_rejects_misaligned_provenance():
    with pytest.raises(ValidationError, match="align with title_variants"):
        SearchPlan(
            title_variants=["Data analyst"],
            location="Toronto",
            country_code="ca",
            target_postings=100,
            provenance=SearchPlanProvenance(
                title_variants=[],
                location=ConstraintOrigin.USER_EXPLICIT,
                country_code=ConstraintOrigin.DERIVED,
                date_from=ConstraintOrigin.PLANNER_DEFAULT,
                date_to=ConstraintOrigin.PLANNER_DEFAULT,
                target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            ),
        )
