import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.metrics import (
    batch_postings,
    calculate_compensation_analysis,
    calculate_demand_metrics,
    deduplicate_postings,
    linear_percentile,
)
from analysis.skills import analyze_skills, extract_skills
from schemas import (
    MAX_POSTINGS_PER_ANALYSIS_BATCH,
    NormalizedJobPosting,
)


def make_posting(job_id="posting-1", **overrides):
    values = {
        "job_id": job_id,
        "title": "Software Engineer",
        "company": "Example Company",
        "location": "Example City",
    }
    values.update(overrides)
    return NormalizedJobPosting(**values)


def test_empty_input_returns_empty_metrics_and_schema_results():
    demand = calculate_demand_metrics([])
    compensation = calculate_compensation_analysis([])
    skills = analyze_skills([])

    assert demand == {
        "posting_count": 0,
        "title_counts": {},
        "location_counts": {},
    }
    assert compensation.total_postings == 0
    assert compensation.salary_disclosed_postings == 0
    assert compensation.disclosure_rate_percent == Decimal("0.00")
    assert compensation.salary_distributions == []
    assert skills.description_posting_count == 0
    assert skills.skills == []
    assert batch_postings([]) == []


def test_postings_are_deduplicated_by_job_id_preserving_the_first():
    first = make_posting(
        title="First Dummy Title",
        location="First Dummy Location",
        description="Python",
        salary_min=Decimal("80000"),
        salary_currency="USD",
        salary_period="annual",
    )
    duplicate = make_posting(
        title="Later Dummy Title",
        location="Later Dummy Location",
        description="SQL",
        salary_min=Decimal("90000"),
        salary_currency="USD",
        salary_period="annual",
    )

    unique = deduplicate_postings([first, duplicate])
    demand = calculate_demand_metrics([first, duplicate])
    compensation = calculate_compensation_analysis([first, duplicate])
    skills = analyze_skills([first, duplicate])

    assert unique == [first]
    assert demand["posting_count"] == 1
    assert demand["title_counts"] == {"First Dummy Title": 1}
    assert demand["location_counts"] == {"First Dummy Location": 1}
    assert compensation.salary_disclosed_postings == 1
    assert compensation.salary_distributions[0].median == Decimal("80000")
    assert [(item.skill, item.posting_count) for item in skills.skills] == [
        ("Python", 1)
    ]


def test_one_posting_produces_deterministic_demand_counts():
    posting = make_posting(title="Data Analyst", location="Example City")

    assert calculate_demand_metrics([posting]) == {
        "posting_count": 1,
        "title_counts": {"Data Analyst": 1},
        "location_counts": {"Example City": 1},
    }


@pytest.mark.parametrize(
    ("posting_count", "expected_batch_lengths"),
    [
        (0, []),
        (1, [1]),
        (200, [200]),
        (201, [200, 1]),
        (401, [200, 200, 1]),
    ],
)
def test_batching_preserves_order_without_loss_or_duplication(
    posting_count,
    expected_batch_lengths,
):
    postings = [
        make_posting(job_id=f"posting-{index}")
        for index in range(posting_count)
    ]

    batches = batch_postings(postings)

    assert [len(batch) for batch in batches] == expected_batch_lengths
    assert all(len(batch) <= MAX_POSTINGS_PER_ANALYSIS_BATCH for batch in batches)
    assert [posting for batch in batches for posting in batch] == postings


def test_missing_salary_bounds_are_not_treated_as_zero():
    no_salary = make_posting(job_id="no-salary")
    one_bound = make_posting(
        job_id="one-bound",
        salary_max=Decimal("90000"),
        salary_currency="USD",
        salary_period="annual",
    )

    result = calculate_compensation_analysis([no_salary, one_bound])

    assert result.total_postings == 2
    assert result.salary_disclosed_postings == 1
    assert result.disclosure_rate_percent == Decimal("50.00")
    assert len(result.salary_distributions) == 1
    assert result.salary_distributions[0].median == Decimal("90000")


def test_salary_missing_currency_or_period_is_disclosed_but_not_comparable():
    missing_period = make_posting(
        job_id="missing-period",
        salary_min=Decimal("70000"),
        salary_currency="USD",
    )
    missing_currency = make_posting(
        job_id="missing-currency",
        salary_max=Decimal("80000"),
        salary_period="annual",
    )

    result = calculate_compensation_analysis([missing_period, missing_currency])

    assert result.salary_disclosed_postings == 2
    assert result.disclosure_rate_percent == Decimal("100.00")
    assert result.salary_distributions == []
    assert len(result.limitations) == 1
    assert "lacked an explicit currency or salary period" in result.limitations[0]


def test_salary_records_are_grouped_by_currency_and_period():
    postings = [
        make_posting(
            job_id="usd-annual-1",
            salary_min=Decimal("80000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        make_posting(
            job_id="usd-annual-2",
            salary_min=Decimal("90000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        make_posting(
            job_id="cad-annual",
            salary_min=Decimal("85000"),
            salary_currency="CAD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        make_posting(
            job_id="usd-hourly",
            salary_min=Decimal("45"),
            salary_currency="USD",
            salary_period="hourly",
            salary_is_predicted=False,
        ),
    ]

    result = calculate_compensation_analysis(postings)

    assert [
        (item.currency, item.period, item.sample_count)
        for item in result.salary_distributions
    ] == [
        ("CAD", "annual", 1),
        ("USD", "annual", 2),
        ("USD", "hourly", 1),
    ]


def test_predicted_non_predicted_and_unknown_salary_statuses_are_separate():
    postings = [
        make_posting(
            job_id="predicted",
            salary_min=Decimal("90000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=True,
        ),
        make_posting(
            job_id="not-predicted",
            salary_min=Decimal("95000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=False,
        ),
        make_posting(
            job_id="unknown-status",
            salary_min=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
            salary_is_predicted=None,
        ),
    ]

    result = calculate_compensation_analysis(postings)

    assert [
        item.salary_is_predicted for item in result.salary_distributions
    ] == [None, False, True]
    assert [item.sample_count for item in result.salary_distributions] == [1, 1, 1]


def test_complete_salary_ranges_record_only_midpoint_assumption():
    postings = [
        make_posting(
            job_id="range-one",
            salary_min=Decimal("80000"),
            salary_max=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
        ),
        make_posting(
            job_id="range-two",
            salary_min=Decimal("90000"),
            salary_max=Decimal("110000"),
            salary_currency="USD",
            salary_period="annual",
        ),
    ]

    distribution = calculate_compensation_analysis(postings).salary_distributions[0]

    assert distribution.sample_count == 2
    assert distribution.assumptions == [
        "Salary ranges with both bounds use their arithmetic midpoint."
    ]


def test_single_bound_salaries_record_only_single_bound_assumption():
    postings = [
        make_posting(
            job_id="minimum-only",
            salary_min=Decimal("80000"),
            salary_currency="USD",
            salary_period="annual",
        ),
        make_posting(
            job_id="maximum-only",
            salary_max=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
        ),
    ]

    distribution = calculate_compensation_analysis(postings).salary_distributions[0]

    assert distribution.sample_count == 2
    assert distribution.assumptions == [
        "Salary records with one bound use that stated bound."
    ]


def test_mixed_salary_bounds_record_both_assumptions():
    postings = [
        make_posting(
            job_id="range",
            salary_min=Decimal("80000"),
            salary_max=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
        ),
        make_posting(
            job_id="single-bound",
            salary_min=Decimal("90000"),
            salary_currency="USD",
            salary_period="annual",
        ),
    ]

    distribution = calculate_compensation_analysis(postings).salary_distributions[0]

    assert distribution.sample_count == 2
    assert distribution.median == Decimal("90000")
    assert distribution.assumptions == [
        "Salary ranges with both bounds use their arithmetic midpoint.",
        "Salary records with one bound use that stated bound.",
    ]


def test_percentiles_use_linear_interpolation():
    postings = [
        make_posting(
            job_id=f"salary-{salary}",
            salary_min=Decimal(salary),
            salary_currency="USD",
            salary_period="annual",
        )
        for salary in ("10", "20", "30", "40")
    ]

    result = calculate_compensation_analysis(postings)
    distribution = result.salary_distributions[0]

    assert distribution.p25 == Decimal("17.5")
    assert distribution.median == Decimal("25")
    assert distribution.p75 == Decimal("32.5")
    assert linear_percentile(
        [Decimal("10"), Decimal("20"), Decimal("30"), Decimal("40")],
        25,
    ) == Decimal("17.5")


def test_disclosure_and_skill_prevalence_percentages_round_to_two_places():
    postings = [
        make_posting(
            job_id="one-salary-one-skill",
            description="Python",
            salary_min=Decimal("100"),
            salary_currency="USD",
            salary_period="annual",
        ),
        *[
            make_posting(
                job_id=f"no-salary-no-skill-{index}",
                description="Communication and teamwork.",
            )
            for index in range(5)
        ],
    ]

    compensation = calculate_compensation_analysis(postings)
    skills = analyze_skills(postings)

    assert compensation.disclosure_rate_percent == Decimal("16.67")
    assert skills.description_posting_count == 6
    assert skills.skills[0].prevalence_percent == Decimal("16.67")


def test_skill_extraction_normalizes_aliases_and_counts_repeats_once_per_posting():
    posting = make_posting(
        description=(
            "Python, Python 3, and PYTHON; JS and JavaScript; "
            "SQL and structured query language."
        ),
    )

    skills = extract_skills(posting.description)
    analysis = analyze_skills([posting])

    assert skills == ["JavaScript", "Python", "SQL"]
    assert [(item.skill, item.posting_count) for item in analysis.skills] == [
        ("JavaScript", 1),
        ("Python", 1),
        ("SQL", 1),
    ]


def test_alias_map_and_word_boundaries_avoid_substring_matches():
    assert extract_skills("JS and structured query language") == [
        "JavaScript",
        "SQL",
    ]
    assert extract_skills("Node.js") == ["Node.js"]
    assert extract_skills("NoSQL, JavaScripted, Pythonista, and HTML") == []


@pytest.mark.parametrize("alias", ["postgres", "postgresql", "postgre sql"])
def test_postgresql_aliases_normalize_individually(alias):
    assert extract_skills(alias) == ["PostgreSQL"]


def test_postgresql_alias_matching_is_case_insensitive_and_boundary_aware():
    assert extract_skills("POSTGRES, PostgreSQL, and POSTGRE SQL") == [
        "PostgreSQL"
    ]
    assert extract_skills("mypostgres and postgresqlish") == []
    assert extract_skills("Postgre SQL and separate SQL work") == [
        "PostgreSQL",
        "SQL",
    ]


def test_postgresql_alias_variants_count_once_per_posting_and_across_postings():
    first = make_posting(
        job_id="postgres-one",
        description="Postgres, PostgreSQL, and postgre sql.",
    )
    second = make_posting(
        job_id="postgres-two",
        description="POSTGRESQL and Python.",
    )
    other_skill = make_posting(
        job_id="other-skill",
        description="Tableau.",
    )
    missing_description = make_posting(job_id="missing-description")

    result = analyze_skills(
        [first, second, other_skill, missing_description]
    )
    postgres_skill = next(
        skill for skill in result.skills if skill.skill == "PostgreSQL"
    )

    assert result.description_posting_count == 3
    assert postgres_skill.posting_count == 2
    assert postgres_skill.prevalence_percent == Decimal("66.67")


def test_skill_prevalence_uses_only_unique_postings_with_descriptions():
    described = make_posting(job_id="described", description="Python and SQL.")
    duplicate = make_posting(
        job_id="described",
        description="Python and JavaScript.",
    )
    missing_description = make_posting(job_id="missing-description")

    result = analyze_skills([described, duplicate, missing_description])

    assert result.description_posting_count == 1
    assert [(item.skill, item.posting_count) for item in result.skills] == [
        ("Python", 1),
        ("SQL", 1),
    ]
    assert all(item.prevalence_percent == Decimal("100.00") for item in result.skills)
    assert any("lexicon-based" in note for note in result.limitations)


def test_skill_results_sort_by_count_then_alphabetically():
    postings = [
        make_posting(job_id="one", description="Python SQL"),
        make_posting(job_id="two", description="SQL Java"),
        make_posting(job_id="three", description="Java"),
    ]

    result = analyze_skills(postings)

    assert [(item.skill, item.posting_count) for item in result.skills] == [
        ("Java", 2),
        ("SQL", 2),
        ("Python", 1),
    ]


def test_analysis_results_serialize_through_existing_pydantic_schemas():
    postings = [
        make_posting(
            job_id="serialized",
            description="Python and SQL.",
            salary_min=Decimal("80000"),
            salary_max=Decimal("100000"),
            salary_currency="USD",
            salary_period="annual",
        )
    ]
    compensation = calculate_compensation_analysis(postings)
    skills = analyze_skills(postings)

    compensation_json = compensation.model_dump_json()
    skills_json = skills.model_dump_json()

    assert json.loads(compensation_json)["salary_distributions"][0]["median"] == "90000"
    assert json.loads(skills_json)["skills"][0]["skill"] == "Python"
    assert type(compensation).model_validate_json(compensation_json) == compensation
    assert type(skills).model_validate_json(skills_json) == skills
