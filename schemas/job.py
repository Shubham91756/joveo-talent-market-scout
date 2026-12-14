from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    model_validator,
)

from schemas.provenance import ConstraintOrigin, JobSearchCriteriaProvenance

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CurrencyCode = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_upper=True,
        pattern=r"^[A-Za-z]{3}$",
    ),
]
CountryCode = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        pattern=r"^[A-Za-z]{2}$",
    ),
]
SalaryPeriod = Literal["hourly", "monthly", "annual"]


class JobSearchCriteria(BaseModel):
    """Validated criteria used to search for relevant job postings."""

    model_config = ConfigDict(extra="forbid")

    role: NonEmptyString = Field(description="Job role or title to search for.")
    location: NonEmptyString = Field(description="Geographic location for the search.")
    country_code: CountryCode = Field(
        description="Required two-letter ISO country code, normalized to lowercase."
    )
    seniority: NonEmptyString | None = Field(
        default=None,
        description="Optional seniority level, such as mid-level or senior.",
    )
    employment_type: NonEmptyString | None = Field(
        default=None,
        description="Optional employment arrangement, such as full-time or contract.",
    )
    remote_preference: Literal["remote", "hybrid", "onsite", "any"] = Field(
        default="any",
        description="Whether to prefer remote, hybrid, onsite, or any work arrangement.",
    )
    currency: CurrencyCode | None = Field(
        default=None,
        description="Optional ISO 4217 currency code preferred for salary information.",
    )
    salary_period: SalaryPeriod | None = Field(
        default=None,
        description=(
            "Optional explicitly requested salary period: hourly, monthly, or annual."
        ),
    )
    search_terms: list[NonEmptyString] = Field(
        default_factory=list,
        description="Additional terms to include when searching job postings.",
    )
    constraint_provenance: JobSearchCriteriaProvenance = Field(
        default_factory=JobSearchCriteriaProvenance,
        description="Known origins for criteria values; untraceable origins remain unknown.",
    )

    @model_validator(mode="before")
    @classmethod
    def mark_unrecorded_provenance_unknown(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value

        updated_value = dict(value)
        raw_provenance = updated_value.get("constraint_provenance")
        if "constraint_provenance" not in updated_value:
            provenance_values: dict[str, object] = {}
        elif isinstance(raw_provenance, JobSearchCriteriaProvenance):
            provenance_values = raw_provenance.model_dump(mode="python")
            if "search_terms" not in raw_provenance.model_fields_set:
                provenance_values.pop("search_terms", None)
        elif isinstance(raw_provenance, dict):
            provenance_values = dict(raw_provenance)
        else:
            return updated_value

        search_terms = updated_value.get("search_terms", [])
        term_count = len(search_terms) if isinstance(search_terms, (list, tuple)) else 0
        provenance_values.setdefault(
            "search_terms",
            [ConstraintOrigin.UNKNOWN] * term_count,
        )
        updated_value["constraint_provenance"] = provenance_values
        return updated_value

    @model_validator(mode="after")
    def validate_search_term_provenance(self) -> Self:
        if len(self.constraint_provenance.search_terms) != len(self.search_terms):
            raise ValueError(
                "constraint_provenance.search_terms must align with search_terms"
            )
        return self


class NormalizedJobPosting(BaseModel):
    """A normalized job posting with salary details kept optional when unavailable."""

    model_config = ConfigDict(extra="forbid")

    job_id: NonEmptyString = Field(description="Identifier for the posting at its source.")
    title: NonEmptyString = Field(description="Title of the advertised job.")
    company: NonEmptyString = Field(description="Name of the hiring company.")
    location: NonEmptyString = Field(description="Posting location or stated work location.")
    description: NonEmptyString | None = Field(
        default=None,
        description="Full or partial job description, if provided by the source.",
    )
    skills: list[NonEmptyString] = Field(
        default_factory=list,
        description="Skills associated with the posting, when available.",
    )
    salary_min: Decimal | None = Field(
        default=None,
        ge=0,
        description="Lowest stated salary amount; None when the source provides no minimum.",
    )
    salary_max: Decimal | None = Field(
        default=None,
        ge=0,
        description="Highest stated salary amount; None when the source provides no maximum.",
    )
    salary_currency: CurrencyCode | None = Field(
        default=None,
        description="ISO 4217 currency code reported for the salary, if known.",
    )
    salary_period: SalaryPeriod | None = Field(
        default=None,
        description="Reported salary period: hourly, monthly, or annual; None if unknown.",
    )
    salary_is_predicted: bool | None = Field(
        default=None,
        description=(
            "True means the salary is an estimate, False means it is not marked as "
            "predicted, and None means the source did not provide this information."
        ),
    )
    posting_date: date | None = Field(
        default=None,
        description="Date the posting was published, if supplied by the source.",
    )
    source_url: HttpUrl | None = Field(
        default=None,
        description="URL of the original job posting, if available.",
    )

    @model_validator(mode="after")
    def validate_salary_range(self) -> Self:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("salary_min must be less than or equal to salary_max")
        return self
