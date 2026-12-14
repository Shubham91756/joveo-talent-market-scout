"""Deterministic, provenance-aware decisions for broadening job searches."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.state import MAX_SEARCH_BROADENING_RETRIES
from schemas import ConstraintOrigin, MAX_TARGET_POSTINGS, SearchPlan

_RELAXABLE_SEARCH_TERM_ORIGINS = {
    ConstraintOrigin.PLANNER_DEFAULT,
    ConstraintOrigin.PLANNER_SUGGESTION,
}
_NO_SAFE_BROADENING_WARNING = (
    "No provenance-approved broadening operation is available; "
    "the search constraints were preserved."
)
_NO_FURTHER_BROADENING_WARNING = (
    "No further provenance-approved broadening operation is available; "
    "the current search plan was preserved."
)

StopReason = Literal[
    "target_reached",
    "retry_limit_reached",
    "no_safe_broadening",
]


class _SearchBroadeningRequest(BaseModel):
    """Validated inputs for one broadening decision."""

    model_config = ConfigDict(extra="forbid")

    current_search_plan: SearchPlan
    collected_postings: int = Field(strict=True, ge=0)
    target_postings: int = Field(strict=True, gt=0, le=MAX_TARGET_POSTINGS)
    retry_count: int = Field(
        strict=True,
        ge=0,
        le=MAX_SEARCH_BROADENING_RETRIES,
    )

    @model_validator(mode="after")
    def target_matches_search_plan(self) -> Self:
        if self.target_postings != self.current_search_plan.target_postings:
            raise ValueError(
                "target_postings must match current_search_plan.target_postings"
            )
        return self


class SearchBroadeningDecision(BaseModel):
    """A validated plan update or a clear reason to stop broadening."""

    model_config = ConfigDict(extra="forbid")

    should_broaden: bool
    updated_search_plan: SearchPlan | None = None
    retry_count: int = Field(
        ge=0,
        le=MAX_SEARCH_BROADENING_RETRIES,
    )
    constraints_changed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    stop_reason: StopReason | None = None

    @model_validator(mode="after")
    def validate_decision_shape(self) -> Self:
        if self.should_broaden:
            if (
                self.updated_search_plan is None
                or not self.constraints_changed
                or self.stop_reason is not None
                or self.retry_count == 0
            ):
                raise ValueError("A broadening decision must include an updated plan")
        elif (
            self.updated_search_plan is not None
            or self.constraints_changed
            or self.stop_reason is None
        ):
            raise ValueError("A stop decision must include only a stop reason")
        return self


def _stop(
    *,
    retry_count: int,
    reason: StopReason,
    warning: str | None = None,
) -> SearchBroadeningDecision:
    return SearchBroadeningDecision(
        should_broaden=False,
        retry_count=retry_count,
        warnings=[warning] if warning is not None else [],
        stop_reason=reason,
    )


def plan_search_broadening(
    current_search_plan: SearchPlan,
    collected_postings: int,
    target_postings: int,
    retry_count: int,
) -> SearchBroadeningDecision:
    """Return one safe broadening step, or a stop decision.

    Planner-default and planner-suggested search terms are removed before any
    other relaxation because the current Adzuna client appends them to its
    ``what`` query. If none remain, a planner-default ``date_from`` may be
    unset while ``date_to`` remains unchanged. This broadens an optional bound
    without inventing a replacement date. All other origins and title variants
    are preserved because title variants are searched independently. The target
    count must match the validated plan.
    """
    request = _SearchBroadeningRequest.model_validate(
        {
            "current_search_plan": current_search_plan,
            "collected_postings": collected_postings,
            "target_postings": target_postings,
            "retry_count": retry_count,
        }
    )
    search_plan = SearchPlan.model_validate(
        request.current_search_plan.model_dump(mode="python")
    )

    if request.collected_postings >= request.target_postings:
        return _stop(
            retry_count=request.retry_count,
            reason="target_reached",
        )
    if request.retry_count >= MAX_SEARCH_BROADENING_RETRIES:
        return _stop(
            retry_count=request.retry_count,
            reason="retry_limit_reached",
            warning=(
                f"Maximum search-broadening retries "
                f"({MAX_SEARCH_BROADENING_RETRIES}) reached."
            ),
        )

    removable_terms = [
        (term, origin)
        for term, origin in zip(
            search_plan.search_terms,
            search_plan.provenance.search_terms,
        )
        if origin in _RELAXABLE_SEARCH_TERM_ORIGINS
    ]
    if removable_terms:
        retained = [
            (term, origin)
            for term, origin in zip(
                search_plan.search_terms,
                search_plan.provenance.search_terms,
            )
            if origin not in _RELAXABLE_SEARCH_TERM_ORIGINS
        ]
        plan_data = search_plan.model_dump(mode="python")
        plan_data["search_terms"] = [term for term, _ in retained]
        plan_data["provenance"]["search_terms"] = [
            origin for _, origin in retained
        ]
        updated_plan = SearchPlan.model_validate(plan_data)
        return SearchBroadeningDecision(
            should_broaden=True,
            updated_search_plan=updated_plan,
            retry_count=request.retry_count + 1,
            constraints_changed=["search_terms"],
        )

    if (
        search_plan.date_from is not None
        and search_plan.provenance.date_from is ConstraintOrigin.PLANNER_DEFAULT
    ):
        plan_data = search_plan.model_dump(mode="python")
        plan_data["date_from"] = None
        updated_plan = SearchPlan.model_validate(plan_data)
        return SearchBroadeningDecision(
            should_broaden=True,
            updated_search_plan=updated_plan,
            retry_count=request.retry_count + 1,
            constraints_changed=["date_from"],
        )

    return _stop(
        retry_count=request.retry_count,
        reason="no_safe_broadening",
        warning=(
            _NO_FURTHER_BROADENING_WARNING
            if request.retry_count
            else _NO_SAFE_BROADENING_WARNING
        ),
    )
