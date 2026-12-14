"""Pure demand, compensation, and posting-batching helpers."""

from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import Decimal

from agent.state import DemandVolumeAnalysis, merge_postings
from schemas import (
    MAX_POSTINGS_PER_ANALYSIS_BATCH,
    CompensationAnalysis,
    NormalizedJobPosting,
    SalaryDistribution,
)
from schemas.brief import _percentage_for_count

def deduplicate_postings(
    postings: Iterable[NormalizedJobPosting],
) -> list[NormalizedJobPosting]:
    """Keep the first posting for each job ID while preserving input order."""
    return merge_postings([], list(postings))


def batch_postings(
    postings: Iterable[NormalizedJobPosting],
) -> list[list[NormalizedJobPosting]]:
    """Split postings into ordered batches no larger than the configured maximum."""
    posting_list = list(postings)
    batch_size = MAX_POSTINGS_PER_ANALYSIS_BATCH
    return [
        posting_list[start : start + batch_size]
        for start in range(0, len(posting_list), batch_size)
    ]


def calculate_demand_metrics(
    postings: Iterable[NormalizedJobPosting],
) -> DemandVolumeAnalysis:
    """Count unique postings and their exact title and location values."""
    unique_postings = deduplicate_postings(postings)
    title_counts = Counter(posting.title for posting in unique_postings)
    location_counts = Counter(posting.location for posting in unique_postings)
    return {
        "posting_count": len(unique_postings),
        "title_counts": dict(sorted(title_counts.items())),
        "location_counts": dict(sorted(location_counts.items())),
    }


def linear_percentile(
    values: Sequence[Decimal],
    percentile: int,
) -> Decimal:
    """Return a percentile using linear interpolation at position (n - 1) * p."""
    if not values:
        raise ValueError("at least one value is required to calculate a percentile")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")

    ordered_values = sorted(values)
    position = Decimal(len(ordered_values) - 1) * Decimal(percentile) / Decimal(100)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered_values) - 1)
    fraction = position - lower_index
    return ordered_values[lower_index] + (
        ordered_values[upper_index] - ordered_values[lower_index]
    ) * fraction


def _representative_salary(posting: NormalizedJobPosting) -> Decimal | None:
    salary_min = posting.salary_min
    salary_max = posting.salary_max
    if salary_min is not None and salary_max is not None:
        if not salary_min.is_finite() or not salary_max.is_finite():
            return None
        return (salary_min + salary_max) / Decimal(2)
    salary = salary_min if salary_min is not None else salary_max
    if salary is not None and not salary.is_finite():
        return None
    return salary


def calculate_compensation_analysis(
    postings: Iterable[NormalizedJobPosting],
) -> CompensationAnalysis:
    """Summarize disclosed salaries without combining incomparable records."""
    unique_postings = deduplicate_postings(postings)
    disclosed_postings = [
        posting
        for posting in unique_postings
        if posting.salary_min is not None or posting.salary_max is not None
    ]
    grouped_values: dict[
        tuple[str, str, bool | None],
        list[Decimal],
    ] = {}
    grouped_assumption_types: dict[
        tuple[str, str, bool | None],
        set[str],
    ] = {}
    incomparable_count = 0
    invalid_value_count = 0

    for posting in disclosed_postings:
        if posting.salary_currency is None or posting.salary_period is None:
            incomparable_count += 1
            continue
        representative_salary = _representative_salary(posting)
        if representative_salary is None:
            invalid_value_count += 1
            continue
        group_key = (
            posting.salary_currency,
            posting.salary_period,
            posting.salary_is_predicted,
        )
        grouped_values.setdefault(group_key, []).append(representative_salary)
        if posting.salary_min is not None and posting.salary_max is not None:
            assumption_type = "midpoint"
        else:
            assumption_type = "single_bound"
        grouped_assumption_types.setdefault(group_key, set()).add(assumption_type)

    distributions: list[SalaryDistribution] = []
    ordered_groups = sorted(
        grouped_values.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            -1 if item[0][2] is None else int(item[0][2]),
        ),
    )
    for (currency, period, is_predicted), salaries in ordered_groups:
        assumption_types = grouped_assumption_types[
            (currency, period, is_predicted)
        ]
        assumptions: list[str] = []
        if "midpoint" in assumption_types:
            assumptions.append(
                "Salary ranges with both bounds use their arithmetic midpoint."
            )
        if "single_bound" in assumption_types:
            assumptions.append("Salary records with one bound use that stated bound.")
        distributions.append(
            SalaryDistribution(
                currency=currency,
                period=period,
                salary_is_predicted=is_predicted,
                sample_count=len(salaries),
                median=linear_percentile(salaries, 50),
                p25=linear_percentile(salaries, 25),
                p75=linear_percentile(salaries, 75),
                assumptions=assumptions,
            )
        )

    limitations: list[str] = []
    if incomparable_count:
        limitations.append(
            f"{incomparable_count} disclosed posting(s) lacked an explicit currency "
            "or salary period and were excluded from salary distributions."
        )
    if invalid_value_count:
        limitations.append(
            f"{invalid_value_count} disclosed posting(s) had non-finite salary values "
            "and were excluded from salary distributions."
        )

    return CompensationAnalysis(
        total_postings=len(unique_postings),
        salary_disclosed_postings=len(disclosed_postings),
        disclosure_rate_percent=_percentage_for_count(
            len(disclosed_postings),
            len(unique_postings),
        ),
        salary_distributions=distributions,
        limitations=limitations,
    )
