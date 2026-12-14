"""Validated search parameters prepared for a job-posting search."""

from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.job import CountryCode, NonEmptyString
from schemas.provenance import ConstraintOrigin, SearchPlanProvenance

MAX_POSTINGS_PER_ANALYSIS_BATCH = 200
MAX_TARGET_POSTINGS = 1000
_ORIGIN_PRECEDENCE = {
    ConstraintOrigin.USER_EXPLICIT: 0,
    ConstraintOrigin.DERIVED: 1,
    ConstraintOrigin.PLANNER_DEFAULT: 2,
    ConstraintOrigin.PLANNER_SUGGESTION: 3,
    ConstraintOrigin.UNKNOWN: 4,
}


def _normalize_search_terms(value: object) -> object:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        return value

    normalized_terms: list[object] = []
    seen_terms: set[str] = set()
    for term in value:
        if not isinstance(term, str):
            normalized_terms.append(term)
            continue
        normalized = " ".join(term.split())
        normalized_key = normalized.casefold()
        if normalized and normalized_key not in seen_terms:
            normalized_terms.append(normalized)
            seen_terms.add(normalized_key)
    return normalized_terms


def _normalize_search_terms_with_origins(
    terms: object,
    origins: object | None,
) -> tuple[object, object]:
    if terms is None:
        terms = []
    if not isinstance(terms, (list, tuple)):
        return terms, origins

    if origins is None:
        aligned_origins: list[object] = [ConstraintOrigin.UNKNOWN] * len(terms)
    elif isinstance(origins, (list, tuple)) and len(origins) == len(terms):
        aligned_origins = list(origins)
    else:
        raise ValueError("provenance.search_terms must align with input search_terms")

    normalized_terms: list[object] = []
    normalized_origins: list[object] = []
    seen_terms: dict[str, int] = {}
    for term, origin in zip(terms, aligned_origins):
        try:
            validated_origin = ConstraintOrigin(origin)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid provenance origin for search term") from error
        if not isinstance(term, str):
            normalized_terms.append(term)
            normalized_origins.append(validated_origin)
            continue
        normalized = " ".join(term.split())
        normalized_key = normalized.casefold()
        if not normalized:
            continue
        index = seen_terms.get(normalized_key)
        if index is not None:
            existing_origin = ConstraintOrigin(normalized_origins[index])
            if (
                _ORIGIN_PRECEDENCE[validated_origin]
                < _ORIGIN_PRECEDENCE[existing_origin]
            ):
                normalized_origins[index] = validated_origin
            continue
        normalized_terms.append(normalized)
        normalized_origins.append(validated_origin)
        seen_terms[normalized_key] = len(normalized_terms) - 1
    return normalized_terms, normalized_origins


class SearchPlan(BaseModel):
    """Validated location, title, time-window, and volume search parameters."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[NonEmptyString] = Field(
        min_length=1,
        description="Alternative job titles to include in the search.",
    )
    location: NonEmptyString = Field(
        description="Geographic location for the job search.",
    )
    country_code: CountryCode = Field(
        description="Required two-letter ISO country code, normalized to lowercase.",
    )
    date_from: date | None = Field(
        default=None,
        description="Optional lower boundary for posting dates.",
    )
    date_to: date | None = Field(
        default=None,
        description="Optional upper boundary for posting dates.",
    )
    target_postings: int = Field(
        gt=0,
        le=MAX_TARGET_POSTINGS,
        description="Desired posting count, capped at the search-volume safety limit.",
    )
    search_terms: list[NonEmptyString] = Field(
        default_factory=list,
        description="Additional terms to include, with blanks and duplicates removed.",
    )
    provenance: SearchPlanProvenance = Field(
        default_factory=SearchPlanProvenance,
        description="Origins aligned with each search constraint; omitted origins are unknown.",
    )

    @model_validator(mode="before")
    @classmethod
    def mark_unrecorded_provenance_unknown(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value

        updated_value = dict(value)
        raw_provenance = updated_value.get("provenance")
        if "provenance" not in updated_value:
            provenance_values: dict[str, object] = {}
        elif isinstance(raw_provenance, SearchPlanProvenance):
            provenance_values = raw_provenance.model_dump(mode="python")
            for list_field in ("title_variants", "search_terms"):
                if list_field not in raw_provenance.model_fields_set:
                    provenance_values.pop(list_field, None)
        elif isinstance(raw_provenance, dict):
            provenance_values = dict(raw_provenance)
        else:
            return updated_value

        title_variants = updated_value.get("title_variants", [])
        title_count = (
            len(title_variants) if isinstance(title_variants, (list, tuple)) else 0
        )
        provenance_values.setdefault(
            "title_variants",
            [ConstraintOrigin.UNKNOWN] * title_count,
        )

        raw_search_origins = provenance_values.get("search_terms")
        if "search_terms" in provenance_values and raw_search_origins is None:
            normalized_terms = _normalize_search_terms(
                updated_value.get("search_terms", [])
            )
            normalized_origins: object = None
        else:
            normalized_terms, normalized_origins = (
                _normalize_search_terms_with_origins(
                    updated_value.get("search_terms", []),
                    raw_search_origins,
                )
            )
        updated_value["search_terms"] = normalized_terms
        provenance_values["search_terms"] = normalized_origins
        updated_value["provenance"] = provenance_values
        return updated_value

    @field_validator("search_terms", mode="before")
    @classmethod
    def normalize_search_terms(cls, value: object) -> object:
        return _normalize_search_terms(value)

    @model_validator(mode="after")
    def validate_title_variants_date_range_and_provenance(self) -> Self:
        normalized_titles = [
            " ".join(title.split()).casefold() for title in self.title_variants
        ]
        if len(normalized_titles) != len(set(normalized_titles)):
            raise ValueError("title_variants must not contain duplicate titles")
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ValueError("date_from must not be later than date_to")
        if len(self.provenance.title_variants) != len(self.title_variants):
            raise ValueError(
                "provenance.title_variants must align with title_variants"
            )
        if len(self.provenance.search_terms) != len(self.search_terms):
            raise ValueError("provenance.search_terms must align with search_terms")
        return self
