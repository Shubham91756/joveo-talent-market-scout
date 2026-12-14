import sys
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schemas import MAX_TARGET_POSTINGS, SearchPlan


def valid_plan_data():
    return {
        "title_variants": ["Data Analyst", "Analytics Associate"],
        "location": "Toronto",
        "country_code": "CA",
        "date_from": date(2025, 1, 1),
        "date_to": date(2025, 1, 31),
        "target_postings": 20,
    }


def test_search_plan_accepts_valid_data():
    plan = SearchPlan(**valid_plan_data())

    assert plan.title_variants == ["Data Analyst", "Analytics Associate"]
    assert plan.location == "Toronto"
    assert plan.country_code == "ca"
    assert plan.date_from == date(2025, 1, 1)
    assert plan.target_postings == 20


@pytest.mark.parametrize(
    "title_variants",
    [
        pytest.param(None, id="missing"),
        pytest.param([], id="empty"),
    ],
)
def test_search_plan_rejects_missing_or_empty_titles(title_variants):
    data = valid_plan_data()
    if title_variants is not None:
        data["title_variants"] = title_variants
    else:
        data.pop("title_variants")

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_search_plan_rejects_blank_title():
    data = valid_plan_data()
    data["title_variants"] = ["   "]

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_search_plan_rejects_blank_location():
    data = valid_plan_data()
    data["location"] = " "

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_search_plan_rejects_case_insensitive_duplicate_titles():
    data = valid_plan_data()
    data["title_variants"] = ["Data Analyst", " data analyst "]

    with pytest.raises(ValidationError, match="duplicate titles"):
        SearchPlan(**data)


@pytest.mark.parametrize("country_code", ["CAN", "1A", ""])
def test_search_plan_rejects_invalid_country_codes(country_code):
    data = valid_plan_data()
    data["country_code"] = country_code

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_search_plan_rejects_reversed_date_range():
    data = valid_plan_data()
    data["date_from"] = date(2025, 2, 1)
    data["date_to"] = date(2025, 1, 1)

    with pytest.raises(ValidationError, match="date_from"):
        SearchPlan(**data)


@pytest.mark.parametrize(
    "target_postings",
    [200, 201, 450],
)
def test_search_plan_accepts_target_posting_counts_above_batch_size(target_postings):
    data = valid_plan_data()
    data["target_postings"] = target_postings

    assert SearchPlan(**data).target_postings == target_postings


@pytest.mark.parametrize(
    "target_postings",
    [0, -1, MAX_TARGET_POSTINGS + 1],
)
def test_search_plan_rejects_invalid_target_posting_counts(target_postings):
    data = valid_plan_data()
    data["target_postings"] = target_postings

    with pytest.raises(ValidationError):
        SearchPlan(**data)


def test_search_plan_removes_blank_and_duplicate_search_terms():
    data = valid_plan_data()
    data["search_terms"] = [
        " SQL ",
        "sql",
        "",
        "   ",
        "Python   developer",
        "python developer",
    ]

    plan = SearchPlan(**data)

    assert plan.search_terms == ["SQL", "Python developer"]


def test_search_plan_defaults_optional_search_terms_to_empty():
    plan = SearchPlan(**valid_plan_data())

    assert plan.search_terms == []
