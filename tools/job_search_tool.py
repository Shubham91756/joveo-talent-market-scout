from datetime import date, datetime, timezone
import os
from typing import Any

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.tools import ToolException

from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    JobSearchCriteria,
    MAX_TARGET_POSTINGS,
    NormalizedJobPosting,
    SearchPlan,
)
from tools.adzuna_client import (
    AdzunaClient,
    AdzunaClientError,
    AdzunaHTTPError,
    AdzunaRequestError,
    AdzunaResponseError,
    AdzunaSearchResult,
    DEFAULT_RESULTS_PER_PAGE,
    MissingAdzunaCredentialsError,
)

MAX_RECORDS_EXAMINED_PER_TITLE_VARIANT = MAX_TARGET_POSTINGS
RECORDS_PER_TARGET_POSTING_BUDGET = 5
_LIVE_SEARCH_ENV = "ADZUNA_LIVE_SEARCH_ENABLED"
_LIVE_SEARCH_DISABLED_WARNING = (
    "Live Adzuna search is disabled; set ADZUNA_LIVE_SEARCH_ENABLED=true to enable it."
)
_DATE_FILTER_WARNING = (
    "Adzuna does not support exact posting-date filtering; results were filtered locally."
)


def _live_search_enabled() -> bool:
    load_dotenv()
    return os.getenv(_LIVE_SEARCH_ENV, "false").strip().casefold() == "true"


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _search_metadata() -> tuple[str, date | None]:
    return ADZUNA_SOURCE_ATTRIBUTION, datetime.now(timezone.utc).date()


def _posting_matches_date_range(
    posting_date: date | None,
    plan: SearchPlan,
) -> bool:
    if plan.date_from is None and plan.date_to is None:
        return True
    if posting_date is None:
        return False
    if plan.date_from is not None and posting_date < plan.date_from:
        return False
    if plan.date_to is not None and posting_date > plan.date_to:
        return False
    return True


def _record_budget_for_title(remaining: int) -> tuple[int, int]:
    """Bound each title search, reserving up to five records per desired posting."""
    results_per_page = min(DEFAULT_RESULTS_PER_PAGE, remaining)
    budget = min(
        MAX_RECORDS_EXAMINED_PER_TITLE_VARIANT,
        max(
            remaining * RECORDS_PER_TARGET_POSTING_BUDGET,
            results_per_page * 2,
        ),
    )
    return budget, results_per_page


@tool("search_jobs", args_schema=SearchPlan)
def search_jobs(**plan_fields: Any) -> dict[str, Any]:
    """Search Adzuna using a validated plan and return normalized postings.

    Live search is disabled unless ADZUNA_LIVE_SEARCH_ENABLED=true. Requested posting
    date bounds are enforced locally because Adzuna does not support exact
    posting-date filtering through the current client.
    """
    plan = SearchPlan.model_validate(plan_fields)
    if not _live_search_enabled():
        return {
            "status": "disabled",
            "postings": [],
            "postings_count": 0,
            "skipped_count": 0,
            "warnings": [_LIVE_SEARCH_DISABLED_WARNING],
            "searches_performed": 0,
            "target_postings": plan.target_postings,
            "target_reached": False,
        }

    postings: list[NormalizedJobPosting] = []
    seen_job_ids: set[str] = set()
    skipped_count = 0
    warnings: list[str] = []
    searches_performed = 0
    date_filtering = plan.date_from is not None or plan.date_to is not None
    filtered_without_date_count = 0

    try:
        for title in plan.title_variants:
            remaining = plan.target_postings - len(postings)
            if remaining <= 0:
                break

            criteria = JobSearchCriteria.model_validate(
                {
                    "role": title,
                    "location": plan.location,
                    "country_code": plan.country_code,
                    "search_terms": plan.search_terms,
                }
            )
            record_budget, results_per_page = _record_budget_for_title(remaining)
            result: AdzunaSearchResult = AdzunaClient(
                max_postings=record_budget,
                results_per_page=results_per_page,
            ).search_jobs(
                criteria,
                posting_filter=lambda posting: _posting_matches_date_range(
                    posting.posting_date,
                    plan,
                ),
                stop_after=remaining,
            )
            searches_performed += 1
            skipped_count += result.skipped_count
            filtered_without_date_count += result.undated_filtered_count
            for warning in result.warnings:
                _append_unique(warnings, warning)

            for posting in result.postings:
                if posting.job_id in seen_job_ids:
                    continue
                seen_job_ids.add(posting.job_id)
                postings.append(posting)
                if len(postings) >= plan.target_postings:
                    break
    except MissingAdzunaCredentialsError:
        raise ToolException(
            "Job search is unavailable because Adzuna credentials are not configured."
        ) from None
    except AdzunaHTTPError as error:
        raise ToolException(
            f"Adzuna job search failed with HTTP status {error.status_code}."
        ) from None
    except AdzunaResponseError:
        raise ToolException("Adzuna returned an invalid job-search response.") from None
    except AdzunaRequestError:
        raise ToolException("Adzuna job search could not complete the request.") from None
    except AdzunaClientError:
        raise ToolException("Adzuna job search failed.") from None

    if date_filtering:
        _append_unique(warnings, _DATE_FILTER_WARNING)
    if filtered_without_date_count:
        _append_unique(
            warnings,
            (
                f"{filtered_without_date_count} posting(s) without a posting date "
                "were excluded because the requested date range could not be checked."
            ),
        )

    source_attribution, collection_date = _search_metadata()
    return {
        "status": "success",
        "source_attribution": source_attribution,
        "collection_date": (
            collection_date.isoformat() if collection_date is not None else None
        ),
        "postings": [posting.model_dump(mode="json") for posting in postings],
        "postings_count": len(postings),
        "skipped_count": skipped_count,
        "warnings": warnings,
        "searches_performed": searches_performed,
        "target_postings": plan.target_postings,
        "target_reached": len(postings) >= plan.target_postings,
    }
