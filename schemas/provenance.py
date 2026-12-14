"""Validated provenance metadata for search constraints."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ConstraintOrigin(str, Enum):
    """Where a search constraint value came from."""

    USER_EXPLICIT = "user_explicit"
    PLANNER_DEFAULT = "planner_default"
    PLANNER_SUGGESTION = "planner_suggestion"
    DERIVED = "derived"
    UNKNOWN = "unknown"


class JobSearchCriteriaProvenance(BaseModel):
    """Origins for criteria fields before they are assembled into a search plan."""

    model_config = ConfigDict(extra="forbid")

    role: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    location: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    country_code: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    seniority: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    employment_type: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    remote_preference: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    currency: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    search_terms: list[ConstraintOrigin] = Field(default_factory=list)


class SearchPlanProvenance(BaseModel):
    """Origins aligned with the constraints stored in a SearchPlan."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[ConstraintOrigin] = Field(default_factory=list)
    location: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    country_code: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    date_from: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    date_to: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    target_postings: ConstraintOrigin = ConstraintOrigin.UNKNOWN
    search_terms: list[ConstraintOrigin] = Field(default_factory=list)
