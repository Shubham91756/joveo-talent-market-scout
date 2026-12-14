import sys
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.adzuna_client as adzuna_client
from schemas import JobSearchCriteria
from tools.adzuna_client import (
    AdzunaClient,
    AdzunaHTTPError,
    AdzunaRequestError,
    AdzunaResponseError,
    MissingAdzunaCredentialsError,
)


class FakeResponse:
    def __init__(self, payload=None, status_code=200, headers=None, json_error=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


@pytest.fixture
def configured_environment(monkeypatch):
    monkeypatch.setattr(adzuna_client, "load_dotenv", lambda: False)
    monkeypatch.setenv("ADZUNA_APP_ID", "dummy-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "dummy-app-key")


def make_criteria(**overrides):
    values = {
        "role": "Dummy Analyst",
        "location": "Example City",
        "country_code": "IN",
    }
    values.update(overrides)
    return JobSearchCriteria(**values)


def make_job(job_id="dummy-1", **overrides):
    record = {
        "id": job_id,
        "title": "Dummy Analyst",
        "description": "Dummy description for client tests.",
        "created": "2025-01-02T12:30:00Z",
        "redirect_url": "https://example.test/jobs/dummy-1",
        "company": {"display_name": "Dummy Company"},
        "location": {"display_name": "Example City"},
        "salary_min": 80000,
        "salary_max": 100000,
        "salary_is_predicted": "1",
    }
    record.update(overrides)
    return record


def make_client(session, **overrides):
    options = {
        "session": session,
        "max_retries": 0,
    }
    options.update(overrides)
    return AdzunaClient(**options)


def test_successful_response_normalization(configured_environment):
    session = Mock()
    session.get.return_value = FakeResponse(
        {
            "count": 1,
            "results": [make_job()],
        }
    )
    client = make_client(session)

    result = client.search_jobs(make_criteria())

    posting = result.postings[0]
    assert posting.job_id == "adzuna:in:dummy-1"
    assert posting.title == "Dummy Analyst"
    assert posting.company == "Dummy Company"
    assert posting.location == "Example City"
    assert posting.skills == []
    assert posting.salary_currency is None
    assert posting.salary_period is None
    assert posting.posting_date.isoformat() == "2025-01-02"
    assert result.skipped_count == 0
    request_url = session.get.call_args.args[0]
    assert request_url.endswith("/jobs/in/search/1")
    assert session.get.call_args.kwargs["timeout"] == (3.05, 15.0)


def test_missing_salary_fields_remain_unset(configured_environment):
    session = Mock()
    session.get.return_value = FakeResponse(
        {"results": [make_job(salary_min=None, salary_max=None, salary_is_predicted=None)]}
    )

    result = make_client(session).search_jobs(make_criteria())

    posting = result.postings[0]
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_currency is None
    assert posting.salary_period is None
    assert posting.salary_is_predicted is None


def test_explicit_salary_currency_and_period_are_preserved(configured_environment):
    session = Mock()
    session.get.return_value = FakeResponse(
        {
            "results": [
                make_job(
                    salary_min=900000,
                    salary_max=1200000,
                    salary_currency="INR",
                    salary_period="annual",
                    salary_is_predicted="0",
                )
            ]
        }
    )

    posting = make_client(session).search_jobs(make_criteria()).postings[0]

    assert posting.salary_min == 900000
    assert posting.salary_max == 1200000
    assert posting.salary_currency == "INR"
    assert posting.salary_period == "annual"
    assert posting.salary_is_predicted is False


@pytest.mark.parametrize(
    ("source_value", "expected"),
    [("1", True), ("0", False), (None, None)],
)
def test_salary_prediction_status_is_preserved(
    configured_environment,
    source_value,
    expected,
):
    session = Mock()
    session.get.return_value = FakeResponse(
        {"results": [make_job(salary_is_predicted=source_value)]}
    )

    result = make_client(session).search_jobs(make_criteria())

    assert result.postings[0].salary_is_predicted is expected


@pytest.mark.parametrize(
    "missing_field",
    ["company", "location"],
)
def test_records_missing_company_or_location_are_skipped(
    configured_environment,
    missing_field,
):
    session = Mock()
    session.get.return_value = FakeResponse(
        {"results": [make_job(**{missing_field: None})]}
    )

    result = make_client(session).search_jobs(make_criteria())

    assert result.postings == []
    assert result.skipped_count == 1


def test_duplicate_postings_are_deduplicated(configured_environment):
    session = Mock()
    duplicate = make_job()
    session.get.return_value = FakeResponse(
        {"count": 2, "results": [duplicate, duplicate]}
    )

    result = make_client(session, max_postings=2).search_jobs(make_criteria())

    assert len(result.postings) == 1
    assert result.skipped_count == 0


def test_pagination_obeys_posting_cap(configured_environment):
    session = Mock()
    session.get.side_effect = [
        FakeResponse(
            {"count": 3, "results": [make_job("dummy-1"), make_job("dummy-2")]}
        ),
        FakeResponse({"count": 3, "results": [make_job("dummy-3")]}),
    ]
    client = make_client(session, max_postings=3, results_per_page=2)

    result = client.search_jobs(make_criteria())

    assert len(result.postings) == 3
    assert [call.args[0].rsplit("/", 1)[-1] for call in session.get.call_args_list] == [
        "1",
        "2",
    ]
    assert [
        call.kwargs["params"]["results_per_page"]
        for call in session.get.call_args_list
    ] == [2, 1]


def test_client_can_be_configured_above_default_posting_limit(
    configured_environment,
):
    client = make_client(Mock(), max_postings=450)

    assert client.max_postings == 450


def test_http_429_retries_and_respects_retry_after(
    configured_environment,
    monkeypatch,
):
    session = Mock()
    session.get.side_effect = [
        FakeResponse(status_code=429, headers={"Retry-After": "2"}),
        FakeResponse({"results": [make_job()]}),
    ]
    delays = []
    monkeypatch.setattr(adzuna_client.time, "sleep", delays.append)
    client = make_client(session, max_retries=1)

    result = client.search_jobs(make_criteria())

    assert len(result.postings) == 1
    assert session.get.call_count == 2
    assert delays == [2.0]


@pytest.mark.parametrize(
    ("retry_after", "expected_delay"),
    [("45", 45.0), ("invalid", 0.25), (None, 0.25), ("-1", 0.25)],
)
def test_http_429_uses_full_valid_delay_or_backoff(
    configured_environment,
    monkeypatch,
    retry_after,
    expected_delay,
):
    session = Mock()
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    session.get.side_effect = [
        FakeResponse(status_code=429, headers=headers),
        FakeResponse({"results": [make_job()]}),
    ]
    delays = []
    monkeypatch.setattr(adzuna_client.time, "sleep", delays.append)
    client = make_client(
        session,
        max_retries=1,
        backoff_factor=0.25,
        max_retry_delay=30,
    )

    client.search_jobs(make_criteria())

    assert delays == [expected_delay]


def test_http_429_respects_http_date_retry_after(
    configured_environment,
    monkeypatch,
):
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=45)
    session = Mock()
    session.get.side_effect = [
        FakeResponse(
            status_code=429,
            headers={"Retry-After": format_datetime(retry_at, usegmt=True)},
        ),
        FakeResponse({"results": [make_job()]}),
    ]
    delays = []
    monkeypatch.setattr(adzuna_client.time, "sleep", delays.append)
    client = make_client(session, max_retries=1, max_retry_delay=30)

    client.search_jobs(make_criteria())

    assert len(delays) == 1
    assert 30 < delays[0] <= 45


@pytest.mark.parametrize("status_code", [500, 502, 503, 504])
def test_transient_5xx_retries_with_backoff(
    configured_environment,
    monkeypatch,
    status_code,
):
    session = Mock()
    session.get.side_effect = [
        FakeResponse(status_code=status_code),
        FakeResponse({"results": [make_job()]}),
    ]
    delays = []
    monkeypatch.setattr(adzuna_client.time, "sleep", delays.append)
    client = make_client(session, max_retries=1, backoff_factor=0.25)

    result = client.search_jobs(make_criteria())

    assert len(result.postings) == 1
    assert session.get.call_count == 2
    assert delays == [0.25]


def test_timeout_exhaustion_raises_sanitized_error(
    configured_environment,
    monkeypatch,
):
    session = Mock()
    session.get.side_effect = requests.Timeout("dummy-app-key should not leak")
    monkeypatch.setattr(adzuna_client.time, "sleep", lambda _: None)
    client = make_client(session, max_retries=1, backoff_factor=0)

    with pytest.raises(AdzunaRequestError) as error:
        client.search_jobs(make_criteria())

    assert session.get.call_count == 2
    assert "dummy-app-key" not in str(error.value)


def test_malformed_json_raises_response_error(configured_environment):
    session = Mock()
    session.get.return_value = FakeResponse(json_error=ValueError("invalid JSON"))

    with pytest.raises(AdzunaResponseError, match="not valid JSON"):
        make_client(session).search_jobs(make_criteria())


def test_missing_results_field_raises_response_error(configured_environment):
    session = Mock()
    session.get.return_value = FakeResponse({"count": 0})

    with pytest.raises(AdzunaResponseError, match="results list"):
        make_client(session).search_jobs(make_criteria())


def test_missing_api_credentials_raise_clear_error(monkeypatch):
    monkeypatch.setattr(adzuna_client, "load_dotenv", lambda: False)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    with pytest.raises(MissingAdzunaCredentialsError):
        AdzunaClient(session=Mock())


@pytest.mark.parametrize("status_code", [400, 404, 501, 505])
def test_non_retryable_http_error_is_not_retried(
    configured_environment,
    status_code,
):
    session = Mock()
    session.get.return_value = FakeResponse(status_code=status_code)

    with pytest.raises(AdzunaHTTPError) as error:
        make_client(session, max_retries=2).search_jobs(make_criteria())

    assert error.value.status_code == status_code
    assert session.get.call_count == 1
