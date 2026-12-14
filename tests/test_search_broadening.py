from datetime import date
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.search_broadening import (
    SearchBroadeningDecision,
    plan_search_broadening,
)
from agent.state import MAX_SEARCH_BROADENING_RETRIES
from schemas import (
    ConstraintOrigin,
    MAX_TARGET_POSTINGS,
    SearchPlan,
    SearchPlanProvenance,
)


def make_plan(
    *,
    title_variants=None,
    title_origins=None,
    search_terms=None,
    search_term_origins=None,
    date_from=date(2026, 1, 1),
    date_to=date(2026, 1, 31),
    date_from_origin=ConstraintOrigin.PLANNER_DEFAULT,
    date_to_origin=ConstraintOrigin.PLANNER_DEFAULT,
    location_origin=ConstraintOrigin.USER_EXPLICIT,
    country_origin=ConstraintOrigin.DERIVED,
    target_postings=100,
):
    title_variants = title_variants or ["Data analyst", "Business analyst"]
    title_origins = title_origins or [
        ConstraintOrigin.USER_EXPLICIT,
        ConstraintOrigin.PLANNER_SUGGESTION,
    ]
    search_terms = search_terms or []
    search_term_origins = search_term_origins or [
        ConstraintOrigin.UNKNOWN
    ] * len(search_terms)
    return SearchPlan(
        title_variants=title_variants,
        location="Toronto",
        country_code="ca",
        date_from=date_from,
        date_to=date_to,
        target_postings=target_postings,
        search_terms=search_terms,
        provenance=SearchPlanProvenance(
            title_variants=title_origins,
            location=location_origin,
            country_code=country_origin,
            date_from=date_from_origin,
            date_to=date_to_origin,
            target_postings=ConstraintOrigin.PLANNER_DEFAULT,
            search_terms=search_term_origins,
        ),
    )


def decide(
    plan,
    *,
    collected_postings=0,
    target_postings=None,
    retry_count=0,
):
    return plan_search_broadening(
        current_search_plan=plan,
        collected_postings=collected_postings,
        target_postings=(
            plan.target_postings if target_postings is None else target_postings
        ),
        retry_count=retry_count,
    )


@pytest.mark.parametrize("collected_postings", [100, 125])
def test_target_reached_or_exceeded_stops_without_broadening(collected_postings):
    plan = make_plan()

    decision = decide(plan, collected_postings=collected_postings)

    assert isinstance(decision, SearchBroadeningDecision)
    assert decision.should_broaden is False
    assert decision.updated_search_plan is None
    assert decision.retry_count == 0
    assert decision.constraints_changed == []
    assert decision.stop_reason == "target_reached"


def test_underfilled_plan_with_suggested_title_keeps_titles_and_unsets_default_date():
    plan = make_plan()

    decision = decide(plan)

    assert decision.should_broaden is True
    assert decision.updated_search_plan is not None
    assert decision.updated_search_plan.title_variants == plan.title_variants
    assert (
        decision.updated_search_plan.provenance.title_variants
        == plan.provenance.title_variants
    )
    assert decision.updated_search_plan.date_from is None
    assert decision.updated_search_plan.date_to == plan.date_to
    assert decision.constraints_changed == ["date_from"]
    assert decision.retry_count == 1
    assert decision.stop_reason is None


def test_user_explicit_title_variants_are_preserved():
    plan = make_plan(
        title_variants=["Data analyst", "Business analyst"],
        title_origins=[
            ConstraintOrigin.USER_EXPLICIT,
            ConstraintOrigin.USER_EXPLICIT,
        ],
        search_terms=["term"],
        search_term_origins=[ConstraintOrigin.PLANNER_SUGGESTION],
    )

    decision = decide(plan)

    assert decision.should_broaden is True
    assert decision.updated_search_plan is not None
    assert decision.updated_search_plan.title_variants == plan.title_variants
    assert (
        decision.updated_search_plan.provenance.title_variants
        == plan.provenance.title_variants
    )


def test_user_explicit_search_terms_are_preserved():
    plan = make_plan(
        search_terms=["SQL"],
        search_term_origins=[ConstraintOrigin.USER_EXPLICIT],
    )

    decision = decide(plan)

    assert decision.should_broaden is True
    assert decision.updated_search_plan is not None
    assert decision.updated_search_plan.search_terms == ["SQL"]
    assert decision.updated_search_plan.provenance.search_terms == [
        ConstraintOrigin.USER_EXPLICIT
    ]


def test_derived_search_and_location_constraints_are_preserved():
    plan = make_plan(
        search_terms=["SQL"],
        search_term_origins=[ConstraintOrigin.DERIVED],
        date_from_origin=ConstraintOrigin.DERIVED,
        location_origin=ConstraintOrigin.DERIVED,
        country_origin=ConstraintOrigin.DERIVED,
    )

    decision = decide(plan)

    assert decision.should_broaden is False
    assert decision.stop_reason == "no_safe_broadening"
    assert decision.retry_count == 0
    assert decision.updated_search_plan is None
    assert plan.search_terms == ["SQL"]
    assert plan.provenance.search_terms == [ConstraintOrigin.DERIVED]
    assert plan.date_from == date(2026, 1, 1)
    assert plan.provenance.date_from is ConstraintOrigin.DERIVED
    assert plan.location == "Toronto"
    assert plan.country_code == "ca"


def test_unknown_search_and_location_constraints_are_preserved():
    plan = make_plan(
        search_terms=["SQL"],
        search_term_origins=[ConstraintOrigin.UNKNOWN],
        date_from_origin=ConstraintOrigin.UNKNOWN,
        location_origin=ConstraintOrigin.UNKNOWN,
        country_origin=ConstraintOrigin.UNKNOWN,
    )

    decision = decide(plan)

    assert decision.should_broaden is False
    assert decision.stop_reason == "no_safe_broadening"
    assert decision.retry_count == 0
    assert plan.search_terms == ["SQL"]
    assert plan.provenance.search_terms == [ConstraintOrigin.UNKNOWN]
    assert plan.date_from == date(2026, 1, 1)
    assert plan.location == "Toronto"
    assert plan.country_code == "ca"


def test_no_safe_broadening_warning_accounts_for_prior_successful_retries():
    plan = make_plan(date_from=None)

    initial_decision = decide(plan)
    after_successful_retry = decide(plan, retry_count=1)

    assert initial_decision.warnings == [
        "No provenance-approved broadening operation is available; "
        "the search constraints were preserved."
    ]
    assert after_successful_retry.warnings == [
        "No further provenance-approved broadening operation is available; "
        "the current search plan was preserved."
    ]


def test_planner_default_search_terms_are_removed_before_widening_dates():
    plan = make_plan(
        search_terms=["default term"],
        search_term_origins=[ConstraintOrigin.PLANNER_DEFAULT],
    )

    decision = decide(plan)

    assert decision.should_broaden is True
    assert decision.updated_search_plan is not None
    assert decision.updated_search_plan.search_terms == []
    assert decision.updated_search_plan.provenance.search_terms == []
    assert decision.updated_search_plan.date_from == plan.date_from
    assert decision.constraints_changed == ["search_terms"]
    assert decision.retry_count == 1


def test_planner_suggestion_search_terms_are_removed_with_aligned_provenance():
    plan = make_plan(
        search_terms=["SQL", "Python"],
        search_term_origins=[
            ConstraintOrigin.PLANNER_SUGGESTION,
            ConstraintOrigin.USER_EXPLICIT,
        ],
    )

    decision = decide(plan)
    updated_plan = decision.updated_search_plan

    assert decision.should_broaden is True
    assert updated_plan is not None
    assert updated_plan.search_terms == ["Python"]
    assert updated_plan.provenance.search_terms == [
        ConstraintOrigin.USER_EXPLICIT
    ]
    assert len(updated_plan.title_variants) == len(
        updated_plan.provenance.title_variants
    )
    assert len(updated_plan.search_terms) == len(
        updated_plan.provenance.search_terms
    )


def test_broadening_does_not_introduce_duplicate_titles_or_search_terms():
    plan = make_plan(
        title_variants=["Data analyst", "Business analyst"],
        title_origins=[
            ConstraintOrigin.USER_EXPLICIT,
            ConstraintOrigin.PLANNER_SUGGESTION,
        ],
        search_terms=["SQL", " sql ", "Go"],
        search_term_origins=[
            ConstraintOrigin.USER_EXPLICIT,
            ConstraintOrigin.PLANNER_SUGGESTION,
            ConstraintOrigin.UNKNOWN,
        ],
    )

    decision = decide(plan)
    updated_plan = decision.updated_search_plan

    assert updated_plan is not None
    assert updated_plan.title_variants == ["Data analyst", "Business analyst"]
    assert updated_plan.search_terms == ["SQL", "Go"]
    assert len(
        {" ".join(title.split()).casefold() for title in updated_plan.title_variants}
    ) == len(updated_plan.title_variants)
    assert len(
        {" ".join(term.split()).casefold() for term in updated_plan.search_terms}
    ) == len(updated_plan.search_terms)


def test_default_date_relaxation_unsets_only_the_lower_date_boundary():
    plan = make_plan(
        date_from=date(2026, 1, 15),
        date_to=date(2026, 1, 31),
        date_from_origin=ConstraintOrigin.PLANNER_DEFAULT,
        date_to_origin=ConstraintOrigin.USER_EXPLICIT,
    )

    decision = decide(plan)
    updated_plan = decision.updated_search_plan

    assert updated_plan is not None
    assert updated_plan.date_from is None
    assert updated_plan.date_to == plan.date_to
    assert updated_plan.provenance.date_to is ConstraintOrigin.USER_EXPLICIT


def test_retry_count_increments_and_each_plan_is_broader_than_previous():
    plan = make_plan(
        search_terms=["optional term"],
        search_term_origins=[ConstraintOrigin.PLANNER_SUGGESTION],
    )

    first = decide(plan, retry_count=0)
    assert first.should_broaden is True
    assert first.retry_count == 1
    assert first.updated_search_plan is not None

    second = decide(first.updated_search_plan, retry_count=first.retry_count)

    assert second.should_broaden is True
    assert second.retry_count == 2
    assert second.updated_search_plan is not None
    assert second.updated_search_plan != first.updated_search_plan
    assert first.updated_search_plan.date_from is not None
    assert second.updated_search_plan.date_from is None
    assert second.updated_search_plan.search_terms == []


def test_retry_limit_returns_stop_decision_without_incrementing():
    plan = make_plan()

    decision = decide(
        plan,
        retry_count=MAX_SEARCH_BROADENING_RETRIES,
    )

    assert decision.should_broaden is False
    assert decision.updated_search_plan is None
    assert decision.retry_count == MAX_SEARCH_BROADENING_RETRIES
    assert decision.constraints_changed == []
    assert decision.stop_reason == "retry_limit_reached"
    assert decision.warnings


def test_no_safe_change_returns_clear_stop_without_incrementing():
    plan = make_plan(
        date_from_origin=ConstraintOrigin.USER_EXPLICIT,
        date_to_origin=ConstraintOrigin.USER_EXPLICIT,
        location_origin=ConstraintOrigin.USER_EXPLICIT,
        country_origin=ConstraintOrigin.USER_EXPLICIT,
    )

    decision = decide(plan)

    assert decision.should_broaden is False
    assert decision.updated_search_plan is None
    assert decision.retry_count == 0
    assert decision.constraints_changed == []
    assert decision.stop_reason == "no_safe_broadening"
    assert "No provenance-approved" in decision.warnings[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("collected_postings", -1),
        ("target_postings", 0),
        ("target_postings", MAX_TARGET_POSTINGS + 1),
        ("retry_count", -1),
        ("retry_count", MAX_SEARCH_BROADENING_RETRIES + 1),
    ],
)
def test_invalid_broadening_counts_are_rejected(field, value):
    plan = make_plan()
    arguments = {
        "current_search_plan": plan,
        "collected_postings": 0,
        "target_postings": plan.target_postings,
        "retry_count": 0,
    }
    arguments[field] = value

    with pytest.raises(ValidationError):
        plan_search_broadening(**arguments)


def test_target_must_match_search_plan_target():
    plan = make_plan(target_postings=100)

    with pytest.raises(ValidationError, match="must match"):
        decide(plan, target_postings=101)


def test_non_integer_counts_are_rejected():
    plan = make_plan()

    with pytest.raises(ValidationError):
        decide(plan, collected_postings=True)

    with pytest.raises(ValidationError):
        decide(plan, retry_count=1.5)


def test_absent_planner_default_date_boundary_is_not_broadened_again():
    plan = make_plan(
        date_from=None,
        date_from_origin=ConstraintOrigin.PLANNER_DEFAULT,
    )

    decision = decide(plan)

    assert decision.should_broaden is False
    assert decision.updated_search_plan is None
    assert decision.retry_count == 0
    assert decision.stop_reason == "no_safe_broadening"
