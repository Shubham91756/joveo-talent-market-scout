from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
import os
import time
from collections.abc import Callable
from typing import Any

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from schemas import JobSearchCriteria, MAX_TARGET_POSTINGS, NormalizedJobPosting

API_BASE_URL = "https://api.adzuna.com/v1/api"
DEFAULT_POSTINGS_PER_SEARCH = 100
MAX_POSTINGS_PER_SEARCH = MAX_TARGET_POSTINGS
DEFAULT_RESULTS_PER_PAGE = 20
MAX_RESULTS_PER_PAGE = 100
TRANSIENT_SERVER_ERROR_STATUS_CODES = {500, 502, 503, 504}


class AdzunaClientError(RuntimeError):
    """Base error for Adzuna client failures."""


class MissingAdzunaCredentialsError(AdzunaClientError):
    """Raised when the required Adzuna credentials are not configured."""


class AdzunaRequestError(AdzunaClientError):
    """Raised when an Adzuna HTTP request fails."""


class AdzunaHTTPError(AdzunaRequestError):
    """Raised for an unsuccessful Adzuna HTTP response."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Adzuna returned HTTP status {status_code}.")


class AdzunaResponseError(AdzunaClientError):
    """Raised when Adzuna returns an invalid response document."""


@dataclass
class AdzunaSearchResult:
    """Normalized postings and diagnostics from one bounded search."""

    postings: list[NormalizedJobPosting]
    skipped_count: int
    warnings: list[str] = field(default_factory=list)
    undated_filtered_count: int = 0


class AdzunaClient:
    """Fetch and normalize Adzuna job listings without exposing credentials."""

    def __init__(
        self,
        *,
        max_postings: int = DEFAULT_POSTINGS_PER_SEARCH,
        results_per_page: int = DEFAULT_RESULTS_PER_PAGE,
        timeout: tuple[float, float] = (3.05, 15.0),
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        max_retry_delay: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        if not 1 <= max_postings <= MAX_POSTINGS_PER_SEARCH:
            raise ValueError(
                f"max_postings must be between 1 and {MAX_POSTINGS_PER_SEARCH}."
            )
        if not 1 <= results_per_page <= MAX_RESULTS_PER_PAGE:
            raise ValueError(
                f"results_per_page must be between 1 and {MAX_RESULTS_PER_PAGE}."
            )
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if backoff_factor < 0 or max_retry_delay < 0:
            raise ValueError("Retry delays cannot be negative.")
        if len(timeout) != 2 or any(value <= 0 for value in timeout):
            raise ValueError("timeout must contain positive connect and read values.")

        load_dotenv()
        self._app_id = os.getenv("ADZUNA_APP_ID")
        self._app_key = os.getenv("ADZUNA_APP_KEY")
        if not self._app_id or not self._app_key:
            raise MissingAdzunaCredentialsError(
                "Set ADZUNA_APP_ID and ADZUNA_APP_KEY in the environment."
            )

        self.max_postings = max_postings
        self.results_per_page = results_per_page
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.max_retry_delay = max_retry_delay
        self._session = session if session is not None else requests.Session()

    def search_jobs(
        self,
        criteria: JobSearchCriteria,
        *,
        posting_filter: Callable[[NormalizedJobPosting], bool] | None = None,
        stop_after: int | None = None,
    ) -> AdzunaSearchResult:
        """Search within the record cap, optionally filtering and stopping early."""
        if not isinstance(criteria, JobSearchCriteria):
            raise TypeError("criteria must be a validated JobSearchCriteria instance.")
        if stop_after is not None and not 1 <= stop_after <= self.max_postings:
            raise ValueError("stop_after must be between 1 and max_postings.")

        params, warnings = self._build_search_params(criteria)
        postings: list[NormalizedJobPosting] = []
        seen_ids: set[str] = set()
        skipped_count = 0
        undated_filtered_count = 0
        records_examined = 0
        page = 1

        while records_examined < self.max_postings:
            page_size = min(
                self.results_per_page,
                self.max_postings - records_examined,
            )
            page_params = {**params, "results_per_page": page_size}
            url = (
                f"{API_BASE_URL}/jobs/{criteria.country_code}"
                f"/search/{page}"
            )
            payload = self._request_json(url, page_params)
            results = payload.get("results")
            if not isinstance(results, list):
                raise AdzunaResponseError(
                    "Adzuna response is missing a valid results list."
                )
            if not results:
                break

            for record in results[:page_size]:
                records_examined += 1
                try:
                    posting = self._normalize_record(record, criteria.country_code)
                except (InvalidOperation, TypeError, ValueError, ValidationError):
                    skipped_count += 1
                    continue

                if posting.job_id in seen_ids:
                    continue
                seen_ids.add(posting.job_id)
                if posting_filter is not None and not posting_filter(posting):
                    skipped_count += 1
                    if posting.posting_date is None:
                        undated_filtered_count += 1
                    continue
                postings.append(posting)
                if stop_after is not None and len(postings) >= stop_after:
                    break

            if (
                records_examined >= self.max_postings
                or len(results) < page_size
                or (
                    stop_after is not None
                    and len(postings) >= stop_after
                )
            ):
                break

            total_count = payload.get("count")
            if (
                isinstance(total_count, int)
                and not isinstance(total_count, bool)
                and total_count >= 0
                and page * self.results_per_page >= total_count
            ):
                break
            page += 1

        return AdzunaSearchResult(
            postings=postings,
            skipped_count=skipped_count,
            warnings=warnings,
            undated_filtered_count=undated_filtered_count,
        )

    def _build_search_params(
        self, criteria: JobSearchCriteria
    ) -> tuple[dict[str, str], list[str]]:
        terms = [criteria.role]
        if criteria.seniority is not None:
            terms.append(criteria.seniority)
        terms.extend(criteria.search_terms)

        params = {
            "app_id": self._app_id or "",
            "app_key": self._app_key or "",
            "what": " ".join(terms),
            "where": criteria.location,
        }
        warnings: list[str] = []

        if criteria.employment_type is not None:
            employment_filter = {
                "full-time": "full_time",
                "full_time": "full_time",
                "part-time": "part_time",
                "part_time": "part_time",
                "contract": "contract",
                "permanent": "permanent",
            }.get(criteria.employment_type.casefold())
            if employment_filter is None:
                terms.append(criteria.employment_type)
                params["what"] = " ".join(terms)
            else:
                params[employment_filter] = "1"

        if criteria.remote_preference != "any":
            warnings.append(
                "Adzuna search has no dedicated remote-work filter; "
                "remote_preference was not applied."
            )
        if criteria.currency is not None:
            warnings.append(
                "Adzuna search has no currency filter; salary_currency remains unknown."
            )

        return params, warnings

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.get(
                    url,
                    params=params,
                    headers={"Accept": "application/json"},
                    timeout=self.timeout,
                )
            except requests.RequestException:
                if attempt >= self.max_retries:
                    raise AdzunaRequestError(
                        "Adzuna request failed after the configured retries."
                    ) from None
                time.sleep(self._retry_delay(attempt))
                continue

            status_code = response.status_code
            if (
                status_code == 429
                or status_code in TRANSIENT_SERVER_ERROR_STATUS_CODES
            ):
                if attempt >= self.max_retries:
                    raise AdzunaHTTPError(status_code)
                retry_after = self._retry_after_seconds(
                    getattr(response, "headers", {}).get("Retry-After")
                )
                time.sleep(self._retry_delay(attempt, retry_after))
                continue
            if not 200 <= status_code <= 299:
                raise AdzunaHTTPError(status_code)

            try:
                payload = response.json()
            except ValueError:
                raise AdzunaResponseError(
                    "Adzuna returned a response that was not valid JSON."
                ) from None
            if not isinstance(payload, dict):
                raise AdzunaResponseError(
                    "Adzuna response JSON must be an object."
                )
            return payload

        raise AdzunaRequestError("Adzuna request failed.")

    def _retry_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
    ) -> float:
        if retry_after is not None:
            return retry_after
        return min(
            self.backoff_factor * (2**attempt),
            self.max_retry_delay,
        )

    def _retry_after_seconds(self, value: str | None) -> float | None:
        if value is None:
            return None
        value = value.strip()
        try:
            if value.isascii() and value.isdecimal():
                return float(int(value))
        except (OverflowError, ValueError):
            return None
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(
            0.0,
            (retry_at - datetime.now(timezone.utc)).total_seconds(),
        )

    @staticmethod
    def _normalize_record(
        record: Any,
        country_code: str,
    ) -> NormalizedJobPosting:
        if not isinstance(record, dict):
            raise TypeError("A job result must be an object.")

        raw_id = record.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            source_id = raw_id.strip()
        elif isinstance(raw_id, int) and not isinstance(raw_id, bool):
            source_id = str(raw_id)
        else:
            raise ValueError("A job result has no valid identifier.")

        return NormalizedJobPosting(
            job_id=f"adzuna:{country_code}:{source_id}",
            title=record.get("title"),
            company=AdzunaClient._nested_display_name(record.get("company")),
            location=AdzunaClient._nested_display_name(record.get("location")),
            description=AdzunaClient._optional_text(record.get("description")),
            skills=[],
            salary_min=AdzunaClient._parse_salary(record.get("salary_min")),
            salary_max=AdzunaClient._parse_salary(record.get("salary_max")),
            salary_currency=record.get("salary_currency"),
            salary_period=record.get("salary_period"),
            salary_is_predicted=AdzunaClient._parse_salary_prediction(
                record.get("salary_is_predicted")
            ),
            posting_date=AdzunaClient._parse_posting_date(record.get("created")),
            source_url=record.get("redirect_url"),
        )

    @staticmethod
    def _nested_display_name(value: Any) -> str:
        if not isinstance(value, dict):
            raise ValueError("A required company or location is missing.")
        display_name = value.get("display_name")
        if not isinstance(display_name, str) or not display_name.strip():
            raise ValueError("A required company or location is missing.")
        return display_name.strip()

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("An optional text field has an invalid value.")
        return value.strip() or None

    @staticmethod
    def _parse_salary(value: Any) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(
            value, (int, float, str, Decimal)
        ):
            raise TypeError("A salary value has an invalid type.")
        try:
            salary = Decimal(str(value))
        except InvalidOperation:
            raise ValueError("A salary value is invalid.") from None
        if not salary.is_finite():
            raise ValueError("A salary value is not finite.")
        return salary

    @staticmethod
    def _parse_salary_prediction(value: Any) -> bool | None:
        if value is None:
            return None
        if value is True or (type(value) is int and value == 1) or value == "1":
            return True
        if value is False or (type(value) is int and value == 0) or value == "0":
            return False
        raise ValueError("A salary prediction flag has an invalid value.")

    @staticmethod
    def _parse_posting_date(value: Any) -> date | None:
        if not isinstance(value, str) or not value.strip():
            return None
        value = value.strip()
        try:
            if "T" in value or " " in value:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
            return date.fromisoformat(value)
        except ValueError:
            return None
