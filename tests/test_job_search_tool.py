import importlib
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.tools import ToolException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.adzuna_client as adzuna_client
import tools.job_search_tool as job_search_tool
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    JobSearchCriteria,
    NormalizedJobPosting,
    SearchPlan,
)
from tools.adzuna_client import (
    AdzunaClientError,
    AdzunaHTTPError,
    AdzunaRequestError,
    AdzunaResponseError,
    AdzunaSearchResult,
    MissingAdzunaCredentialsError,
)


def make_plan_input(
    *,
    title_variants=None,
    target_postings=10,
    date_from=None,
    date_to=None,
):
    return {
        "title_variants": title_variants or ["Dummy Analyst"],
        "location": "Example City",
        "country_code": "IN",
        "date_from": date_from,
        "date_to": date_to,
        "target_postings": target_postings,
        "search_terms": ["dummy skill"],
    }


def make_posting(job_id, posting_date=None):
    return NormalizedJobPosting(
        job_id=job_id,
        title="Dummy Analyst",
        company="Dummy Company",
        location="Example City",
        posting_date=posting_date,
    )


def make_result(postings, *, skipped_count=0, warnings=None):
    return AdzunaSearchResult(
        postings=postings,
        skipped_count=skipped_count,
        warnings=warnings or [],
    )


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200
        self.headers = {}

    def json(self):
        return self.payload


def make_adzuna_record(job_id, posting_date):
    return {
        "id": job_id,
        "title": "Dummy Analyst",
        "created": posting_date,
        "company": {"display_name": "Dummy Company"},
        "location": {"display_name": "Example City"},
        "description": "Dummy description.",
    }


def install_client_factory(monkeypatch, results):
    created = []

    def factory(*, max_postings, results_per_page):
        client = Mock()
        client.search_jobs.return_value = results[len(created)]
        created.append((max_postings, results_per_page, client))
        return client

    monkeypatch.setattr(job_search_tool, "AdzunaClient", factory)
    return created


def install_paginated_client_factory(monkeypatch, responses):
    monkeypatch.setattr(adzuna_client, "load_dotenv", lambda: False)
    monkeypatch.setenv("ADZUNA_APP_ID", "dummy-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy-app-key")
    session = Mock()
    session.get.side_effect = [FakeResponse(response) for response in responses]
    created = []

    def factory(*, max_postings, results_per_page):
        client = adzuna_client.AdzunaClient(
            max_postings=max_postings,
            results_per_page=results_per_page,
            max_retries=0,
            session=session,
        )
        created.append((client.max_postings, client.results_per_page))
        return client

    monkeypatch.setattr(job_search_tool, "AdzunaClient", factory)
    return created, session


def allow_mocked_search_path(monkeypatch):
    monkeypatch.setattr(job_search_tool, "_live_search_enabled", lambda: True)


def test_search_metadata_uses_current_utc_collection_date():
    before = datetime.now(timezone.utc).date()

    attribution, collection_date = job_search_tool._search_metadata()

    after = datetime.now(timezone.utc).date()
    assert attribution == (
        "Job vacancy data sourced from Adzuna. Used for academic research with "
        "permission. Vacancy counts, salary distributions, and skill frequencies "
        "reflect the retrieved sample and collection date."
    )
    assert before <= collection_date <= after


def test_tool_creation_does_not_construct_client_or_make_network_calls():
    with (
        patch.object(
            adzuna_client.AdzunaClient,
            "__init__",
            side_effect=AssertionError("client constructed during tool creation"),
        ) as client_init,
        patch.object(adzuna_client.requests.Session, "get") as session_get,
    ):
        module = importlib.reload(job_search_tool)

    assert module.search_jobs.name == "search_jobs"
    client_init.assert_not_called()
    session_get.assert_not_called()


def test_tool_schema_uses_search_plan_and_excludes_credentials():
    assert set(SearchPlan.model_fields).issubset(job_search_tool.search_jobs.args)
    assert "app_id" not in job_search_tool.search_jobs.args
    assert "app_key" not in job_search_tool.search_jobs.args
    assert "posting-date filtering" in job_search_tool.search_jobs.description
    assert "enforced locally" in job_search_tool.search_jobs.description


def test_disabled_flag_returns_status_without_constructing_client_or_http(
    monkeypatch,
):
    monkeypatch.setattr(job_search_tool, "load_dotenv", lambda: False)
    monkeypatch.delenv("ADZUNA_LIVE_SEARCH_ENABLED", raising=False)
    client_factory = Mock(side_effect=AssertionError("client must not be constructed"))
    monkeypatch.setattr(job_search_tool, "AdzunaClient", client_factory)

    with patch.object(adzuna_client.requests.Session, "get") as session_get:
        output = job_search_tool.search_jobs.invoke(make_plan_input())

    client_factory.assert_not_called()
    session_get.assert_not_called()
    assert output["status"] == "disabled"
    assert output["postings"] == []
    assert output["postings_count"] == 0
    assert output["searches_performed"] == 0
    assert output["target_reached"] is False
    assert "disabled" in output["warnings"][0]


def test_tool_searches_one_title_variant_with_valid_criteria(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    posting = make_posting("adzuna:in:dummy-1")
    created = install_client_factory(
        monkeypatch,
        [make_result([posting], skipped_count=2, warnings=["Dummy source warning."])],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(target_postings=7, title_variants=["Dummy Analyst"])
    )

    assert len(created) == 1
    assert created[0][0] == 35
    client = created[0][2]
    client.search_jobs.assert_called_once()
    criteria = client.search_jobs.call_args.args[0]
    assert isinstance(criteria, JobSearchCriteria)
    assert criteria.role == "Dummy Analyst"
    assert criteria.location == "Example City"
    assert criteria.country_code == "in"
    assert criteria.search_terms == ["dummy skill"]
    assert client.search_jobs.call_args.kwargs["stop_after"] == 7
    assert output["postings_count"] == 1
    assert output["skipped_count"] == 2
    assert output["warnings"] == ["Dummy source warning."]
    assert output["searches_performed"] == 1


def test_multiple_title_variants_fetch_only_the_remaining_target(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    created = install_client_factory(
        monkeypatch,
        [
            make_result(
                [make_posting("job-1"), make_posting("job-2")],
            ),
            make_result(
                [make_posting("job-3"), make_posting("job-4")],
            ),
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            title_variants=["Dummy Analyst", "Business Analyst"],
            target_postings=3,
        )
    )

    assert [maximum for maximum, _, _ in created] == [15, 5]
    assert [
        client.search_jobs.call_args.args[0].role
        for _, _, client in created
    ] == ["Dummy Analyst", "Business Analyst"]
    assert [posting["job_id"] for posting in output["postings"]] == [
        "job-1",
        "job-2",
        "job-3",
    ]
    assert output["target_reached"] is True
    assert output["searches_performed"] == 2


def test_search_stops_early_when_target_is_reached(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    created = install_client_factory(
        monkeypatch,
        [make_result([make_posting("job-1"), make_posting("job-2")])],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            title_variants=["Dummy Analyst", "Business Analyst"],
            target_postings=2,
        )
    )

    assert len(created) == 1
    assert output["searches_performed"] == 1
    assert output["target_reached"] is True
    assert created[0][2].search_jobs.call_args.kwargs["stop_after"] == 2


def test_postings_are_deduplicated_across_title_searches_stably(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    first = make_posting("duplicate-job")
    duplicate = make_posting("duplicate-job")
    later = make_posting("later-job")
    created = install_client_factory(
        monkeypatch,
        [
            make_result([first]),
            make_result([duplicate, later]),
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            title_variants=["Dummy Analyst", "Business Analyst"],
            target_postings=3,
        )
    )

    assert [posting["job_id"] for posting in output["postings"]] == [
        "duplicate-job",
        "later-job",
    ]
    assert output["postings_count"] == 2
    assert output["target_reached"] is False
    assert [maximum for maximum, _, _ in created] == [15, 10]


def test_date_range_filters_inclusively_and_warns_about_local_filtering(
    monkeypatch,
):
    allow_mocked_search_path(monkeypatch)
    created, session = install_paginated_client_factory(
        monkeypatch,
        [
            {
                "count": 10,
                "results": [
                    make_adzuna_record("before-1", "2025-01-09"),
                    make_adzuna_record("before-2", "2025-01-09"),
                ],
            },
            {
                "count": 10,
                "results": [
                    make_adzuna_record("start", "2025-01-10"),
                    make_adzuna_record("end", "2025-01-20"),
                ],
            },
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            target_postings=2,
            date_from=date(2025, 1, 10),
            date_to=date(2025, 1, 20),
        )
    )

    assert created == [(10, 2)]
    assert session.get.call_count == 2
    assert [posting["job_id"] for posting in output["postings"]] == [
        "adzuna:in:start",
        "adzuna:in:end",
    ]
    assert output["skipped_count"] == 2
    assert any("filtered locally" in warning for warning in output["warnings"])
    assert not any("without a posting date" in warning for warning in output["warnings"])


def test_missing_date_records_are_skipped_while_later_pages_are_searched(
    monkeypatch,
):
    allow_mocked_search_path(monkeypatch)
    created, session = install_paginated_client_factory(
        monkeypatch,
        [
            {
                "count": 10,
                "results": [
                    make_adzuna_record("undated-1", None),
                    make_adzuna_record("undated-2", ""),
                ],
            },
            {
                "count": 10,
                "results": [
                    make_adzuna_record("valid-1", "2025-01-10"),
                    make_adzuna_record("valid-2", "2025-01-15"),
                ],
            },
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            target_postings=2,
            date_from=date(2025, 1, 10),
            date_to=date(2025, 1, 20),
        )
    )

    assert created == [(10, 2)]
    assert session.get.call_count == 2
    assert [posting["job_id"] for posting in output["postings"]] == [
        "adzuna:in:valid-1",
        "adzuna:in:valid-2",
    ]
    assert output["skipped_count"] == 2
    assert any("without a posting date" in warning for warning in output["warnings"])


def test_duplicate_postings_across_pages_are_not_counted_as_skipped(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    created, session = install_paginated_client_factory(
        monkeypatch,
        [
            {
                "count": 6,
                "results": [
                    make_adzuna_record("duplicate", "2025-01-10"),
                    make_adzuna_record("other-1", "2025-01-10"),
                    make_adzuna_record("duplicate", "2025-01-10"),
                ],
            },
            {
                "count": 6,
                "results": [
                    make_adzuna_record("duplicate", "2025-01-10"),
                    make_adzuna_record("other-2", "2025-01-10"),
                    make_adzuna_record("other-3", "2025-01-10"),
                ],
            },
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            target_postings=3,
            date_from=date(2025, 1, 10),
            date_to=date(2025, 1, 20),
        )
    )

    assert created == [(15, 3)]
    assert session.get.call_count == 2
    assert [posting["job_id"] for posting in output["postings"]] == [
        "adzuna:in:duplicate",
        "adzuna:in:other-1",
        "adzuna:in:other-2",
    ]
    assert output["skipped_count"] == 0


def test_fetch_stops_at_target_without_exceeding_record_budget(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    created, session = install_paginated_client_factory(
        monkeypatch,
        [
            {
                "count": 100,
                "results": [
                    make_adzuna_record("valid-1", "2025-01-10"),
                    make_adzuna_record("valid-2", "2025-01-10"),
                ],
            }
        ],
    )

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            target_postings=2,
            date_from=date(2025, 1, 10),
            date_to=date(2025, 1, 20),
        )
    )

    assert created == [(10, 2)]
    assert session.get.call_count == 1
    assert output["postings_count"] == 2
    assert output["target_reached"] is True


def test_target_not_reached_after_per_title_record_budget_is_exhausted(
    monkeypatch,
):
    allow_mocked_search_path(monkeypatch)
    pages = [
        {
            "count": 100,
            "results": [
                make_adzuna_record(f"out-of-range-{page * 2 + offset}", "2025-01-01")
                for offset in range(2)
            ],
        }
        for page in range(5)
    ]
    created, session = install_paginated_client_factory(monkeypatch, pages)

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(
            target_postings=2,
            date_from=date(2025, 1, 10),
            date_to=date(2025, 1, 20),
        )
    )

    assert created == [(10, 2)]
    assert session.get.call_count == 5
    assert output["postings_count"] == 0
    assert output["skipped_count"] == 10
    assert output["target_reached"] is False


def test_target_above_default_client_limit_is_passed_through(monkeypatch):
    allow_mocked_search_path(monkeypatch)
    created = install_client_factory(monkeypatch, [make_result([])])

    output = job_search_tool.search_jobs.invoke(
        make_plan_input(target_postings=450)
    )

    assert created[0][0] == 1000
    assert output["target_postings"] == 450
    assert output["target_reached"] is False


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            MissingAdzunaCredentialsError("dummy-app-key"),
            "Adzuna credentials are not configured",
        ),
        (AdzunaHTTPError(429), "HTTP status 429"),
        (AdzunaRequestError("dummy-app-key"), "could not complete the request"),
        (AdzunaResponseError("dummy-app-key"), "invalid job-search response"),
        (AdzunaClientError("dummy-app-key"), "Adzuna job search failed"),
    ],
)
def test_tool_sanitizes_credentials_and_client_errors(
    monkeypatch,
    error,
    expected_message,
):
    allow_mocked_search_path(monkeypatch)
    monkeypatch.setattr(
        job_search_tool,
        "AdzunaClient",
        Mock(side_effect=error),
    )

    with pytest.raises(ToolException) as raised:
        job_search_tool.search_jobs.invoke(make_plan_input())

    assert expected_message in str(raised.value)
    assert "dummy-app-key" not in str(raised.value)


def test_live_search_result_includes_attribution_date_and_is_json_serializable(
    monkeypatch,
):
    allow_mocked_search_path(monkeypatch)
    collection_date = date(2026, 12, 14)
    monkeypatch.setattr(
        job_search_tool,
        "_search_metadata",
        lambda: (ADZUNA_SOURCE_ATTRIBUTION, collection_date),
    )
    install_client_factory(
        monkeypatch,
        [
            make_result(
                [make_posting("adzuna:in:dummy-1", date(2025, 1, 2))],
                skipped_count=1,
                warnings=["Dummy source warning."],
            )
        ],
    )

    output = job_search_tool.search_jobs.invoke(make_plan_input())
    serialized = json.loads(json.dumps(output))

    assert serialized["status"] == "success"
    assert serialized["postings_count"] == 1
    assert serialized["skipped_count"] == 1
    assert serialized["warnings"] == ["Dummy source warning."]
    assert serialized["searches_performed"] == 1
    assert serialized["target_postings"] == 10
    assert serialized["postings"][0]["job_id"] == "adzuna:in:dummy-1"
    assert serialized["source_attribution"] == ADZUNA_SOURCE_ATTRIBUTION
    assert serialized["collection_date"] == "2026-12-14"
