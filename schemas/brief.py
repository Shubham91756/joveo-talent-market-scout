from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from schemas.job import CurrencyCode, NonEmptyString, SalaryPeriod

ConfidenceLevel = Literal["low", "medium", "high"]
OutlookValue = Literal["Favourable", "Competitive", "Hard to fill"]
NonNegativeCount = Annotated[int, Field(ge=0, strict=True)]
PositiveCount = Annotated[int, Field(gt=0, strict=True)]


def _reject_boolean_percentage(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("percentage must be numeric, not boolean")
    return value


def _validate_percentage_precision(value: Decimal) -> Decimal:
    if not value.is_finite() or value.is_zero():
        return value

    decimal_value = value.as_tuple()
    fractional_places = -decimal_value.exponent
    for digit in reversed(decimal_value.digits):
        if digit != 0:
            break
        fractional_places -= 1
    if fractional_places > 2:
        raise ValueError("percentage cannot have more than two decimal places")
    return value


Percentage = Annotated[
    Decimal,
    BeforeValidator(_reject_boolean_percentage),
    Field(ge=0, le=100, allow_inf_nan=False),
    AfterValidator(_validate_percentage_precision),
]

SOURCE_ATTRIBUTION_UNAVAILABLE = "Source attribution unavailable."
ADZUNA_SOURCE_ATTRIBUTION = (
    "Job vacancy data sourced from Adzuna. Used for academic research with "
    "permission. Vacancy counts, salary distributions, and skill frequencies "
    "reflect the retrieved sample and collection date."
)
SIMULATED_SOURCE_ATTRIBUTION = (
    "SIMULATED DATA — local fictional fixtures; not retrieved from Adzuna."
)


def _percentage_for_count(numerator: int, denominator: int) -> Decimal:
    if denominator == 0:
        return Decimal("0.00")
    return (Decimal(numerator) * 100 / Decimal(denominator)).quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP,
    )


class MarketInsight(BaseModel):
    """One evidence-based finding in a market brief."""

    model_config = ConfigDict(extra="forbid")

    finding: NonEmptyString = Field(description="Concise market finding.")
    confidence_level: ConfidenceLevel = Field(
        description="Evidence confidence: low, medium, or high."
    )
    supporting_posting_count: PositiveCount = Field(
        description="Positive number of postings supporting this finding.",
    )

    @model_validator(mode="after")
    def validate_confidence_for_sample_size(self) -> Self:
        if self.supporting_posting_count < 15:
            expected_confidence = "low"
        elif self.supporting_posting_count < 50:
            expected_confidence = "medium"
        else:
            expected_confidence = "high"
        if self.confidence_level != expected_confidence:
            raise ValueError(
                "confidence_level must match the supporting posting count"
            )
        return self


class SalaryBand(BaseModel):
    """A structured salary range, with unknown bounds left unset."""

    model_config = ConfigDict(extra="forbid")

    minimum: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Lower salary bound, if supported by available evidence.",
    )
    maximum: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Upper salary bound, if supported by available evidence.",
    )
    currency: CurrencyCode | None = Field(
        default=None,
        description="ISO 4217 currency code, if known.",
    )
    period: SalaryPeriod | None = Field(
        default=None,
        description="Salary period: hourly, monthly, or annual, if known.",
    )

    @field_validator("minimum", "maximum", mode="before")
    @classmethod
    def reject_boolean_salary_bounds(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("salary bounds must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def validate_salary_range(self) -> Self:
        if self.minimum is None and self.maximum is None:
            raise ValueError("a salary band must include at least one salary bound")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum must be less than or equal to maximum")
        return self


class SalaryDistribution(BaseModel):
    """Salary statistics for one currency, period, and prediction-status group."""

    model_config = ConfigDict(extra="forbid")

    currency: CurrencyCode = Field(
        description="Required currency code shared by this comparable salary group."
    )
    period: SalaryPeriod = Field(
        description="Required salary period shared by this comparable salary group."
    )
    salary_is_predicted: StrictBool | None = Field(
        description="Prediction status for this group; None means the source is unknown."
    )
    sample_count: PositiveCount = Field(
        description="Positive number of unique postings in this distribution."
    )
    median: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
        description="Median representative salary for this group.",
    )
    p25: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
        description="25th percentile representative salary for this group.",
    )
    p75: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
        description="75th percentile representative salary for this group.",
    )
    assumptions: list[NonEmptyString] = Field(
        default_factory=list,
        description="Assumptions used when deriving the representative salary values.",
    )
    limitations: list[NonEmptyString] = Field(
        default_factory=list,
        description="Limitations specific to this salary distribution.",
    )

    @field_validator("median", "p25", "p75", mode="before")
    @classmethod
    def reject_boolean_salary_values(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("salary values must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def validate_percentile_order(self) -> Self:
        if not self.p25 <= self.median <= self.p75:
            raise ValueError("salary percentiles must satisfy p25 <= median <= p75")
        return self


class CompensationAnalysis(BaseModel):
    """Comparable salary distributions and disclosure coverage for a posting set."""

    model_config = ConfigDict(extra="forbid")

    total_postings: NonNegativeCount = Field(
        description="Number of unique postings included in compensation analysis."
    )
    salary_disclosed_postings: NonNegativeCount = Field(
        description="Postings with at least one stated salary bound."
    )
    disclosure_rate_percent: Percentage = Field(
        description=(
            "Salary-disclosed postings as a percentage of all unique postings, "
            "rounded to two decimal places; zero when total_postings is zero."
        )
    )
    salary_distributions: list[SalaryDistribution] = Field(
        default_factory=list,
        description="Separate distributions grouped by currency, period, and prediction status.",
    )
    limitations: list[NonEmptyString] = Field(
        default_factory=list,
        description="Limitations affecting salary comparison or disclosure coverage.",
    )

    @model_validator(mode="after")
    def validate_disclosure_and_distribution_counts(self) -> Self:
        if self.salary_disclosed_postings > self.total_postings:
            raise ValueError("salary_disclosed_postings cannot exceed total_postings")
        expected_rate = _percentage_for_count(
            self.salary_disclosed_postings,
            self.total_postings,
        )
        if self.disclosure_rate_percent != expected_rate:
            raise ValueError(
                "disclosure_rate_percent must match the posting counts "
                "rounded to two decimal places"
            )

        group_keys = [
            (item.currency, item.period, item.salary_is_predicted)
            for item in self.salary_distributions
        ]
        if len(group_keys) != len(set(group_keys)):
            raise ValueError("salary distributions must not repeat a group")
        if (
            sum(item.sample_count for item in self.salary_distributions)
            > self.salary_disclosed_postings
        ):
            raise ValueError(
                "salary distribution samples cannot exceed salary-disclosed postings"
            )
        return self


class SkillPrevalence(BaseModel):
    """Posting count and description-sample prevalence for one skill."""

    model_config = ConfigDict(extra="forbid")

    skill: NonEmptyString = Field(description="Normalized skill name.")
    posting_count: NonNegativeCount = Field(
        description="Number of unique description-bearing postings mentioning the skill."
    )
    prevalence_percent: Percentage = Field(
        description=(
            "Share of description-bearing postings mentioning the skill, "
            "rounded to two decimal places."
        )
    )

class SkillsAnalysis(BaseModel):
    """Skill evidence measured against postings with usable descriptions."""

    model_config = ConfigDict(extra="forbid")

    description_posting_count: NonNegativeCount = Field(
        description="Number of unique postings with a nonempty description."
    )
    skills: list[SkillPrevalence] = Field(
        default_factory=list,
        description="Skill counts and prevalence among description-bearing postings.",
    )
    limitations: list[NonEmptyString] = Field(
        default_factory=list,
        description="Limitations affecting skill extraction or description coverage.",
    )

    @model_validator(mode="after")
    def validate_skill_counts_and_prevalence(self) -> Self:
        skill_keys = [item.skill.casefold() for item in self.skills]
        if len(skill_keys) != len(set(skill_keys)):
            raise ValueError("skills must not contain duplicate normalized names")
        for item in self.skills:
            if item.posting_count > self.description_posting_count:
                raise ValueError(
                    "skill posting_count cannot exceed description_posting_count"
                )
            expected_prevalence = _percentage_for_count(
                item.posting_count,
                self.description_posting_count,
            )
            if item.prevalence_percent != expected_prevalence:
                raise ValueError(
                    "prevalence_percent must match the skill and description counts "
                    "rounded to two decimal places"
                )
        return self


class MarketRecommendations(BaseModel):
    """A hiring recommendation for one suggested job title."""

    model_config = ConfigDict(extra="forbid")

    suggested_job_title: NonEmptyString = Field(
        description="Job title recommended for the hiring need."
    )
    salary_band: SalaryBand | None = Field(
        default=None,
        description="Evidence-supported salary band, or None when salary evidence is absent.",
    )
    priority_skills: list[NonEmptyString] = Field(
        default_factory=list,
        description="Skills to prioritize for this role.",
    )


class HiringOutlook(BaseModel):
    """A controlled hiring-market outlook and its rationale."""

    model_config = ConfigDict(extra="forbid")

    outlook: OutlookValue = Field(
        description="Exactly one of Favourable, Competitive, or Hard to fill."
    )
    reason: NonEmptyString = Field(description="Reason supporting the selected outlook.")


class RunNotes(BaseModel):
    """Structured notes describing the scope and constraints of an analysis run."""

    model_config = ConfigDict(extra="forbid")

    questions_asked: list[str] = Field(
        default_factory=list,
        description="Questions asked while gathering the search requirements.",
    )
    answers_received: list[str] = Field(
        default_factory=list,
        description="Answers received while gathering the search requirements.",
    )
    postings_analysed: NonNegativeCount = Field(
        default=0,
        description="Number of job postings analysed during this run.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made during the analysis.",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Known limitations affecting the analysis.",
    )


class MarketBrief(BaseModel):
    """Structured final market brief suitable for JSON serialization."""

    model_config = ConfigDict(extra="forbid")

    summary: NonEmptyString = Field(description="Concise summary of the market analysis.")
    insights: list[MarketInsight] = Field(
        default_factory=list,
        description="Evidence-based market findings.",
    )
    recommendations: list[MarketRecommendations] = Field(
        default_factory=list,
        description="Role-specific hiring recommendations.",
    )
    hiring_outlook: HiringOutlook = Field(
        description="Overall outlook and the reason for it."
    )
    compensation_analysis: CompensationAnalysis | None = Field(
        default=None,
        description="Structured salary disclosure and distribution evidence, when available.",
    )
    skills_analysis: SkillsAnalysis | None = Field(
        default=None,
        description="Structured skill prevalence evidence, when available.",
    )
    source_attribution: NonEmptyString = Field(
        default=SOURCE_ATTRIBUTION_UNAVAILABLE,
        description="Attribution for the vacancy data used in this brief.",
    )
    collection_date: date | None = Field(
        default=None,
        description=(
            "UTC date the source search completed, distinct from job posting dates; "
            "None for simulated data or when unavailable."
        ),
    )
    run_notes: RunNotes = Field(
        default_factory=RunNotes,
        description="Operational notes about this analysis run.",
    )

    @model_validator(mode="after")
    def validate_source_collection_metadata(self) -> Self:
        if (
            self.source_attribution == ADZUNA_SOURCE_ATTRIBUTION
            and self.collection_date is None
        ):
            raise ValueError("Adzuna attribution requires a collection date")
        if (
            self.source_attribution == SIMULATED_SOURCE_ATTRIBUTION
            and self.collection_date is not None
        ):
            raise ValueError("simulated data must not have an Adzuna collection date")
        return self
