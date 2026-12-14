"""One-request Adzuna smoke test that does not require an LLM or OpenAI credits.

Run from the repository root:
    python -m scripts.adzuna_smoke_test "Data Analyst" "Bangalore" in --limit 5

This script performs one bounded Adzuna search for one title. It does not invoke
LangChain, OpenAI, the LangGraph workflow, or any simulated fixtures.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone

from tools.adzuna_client import AdzunaClient
from schemas import JobSearchCriteria


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch a small sample of real Adzuna postings without an LLM."
    )
    parser.add_argument("role", help="Job title, e.g. Data Analyst")
    parser.add_argument("location", help="Search location, e.g. Bangalore")
    parser.add_argument(
        "country_code",
        help="Two-letter Adzuna country code, e.g. in, gb, us",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        choices=range(1, 11),
        metavar="1-10",
        help="Maximum postings to fetch (default: 5; maximum: 10)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    criteria = JobSearchCriteria(
        role=args.role,
        location=args.location,
        country_code=args.country_code,
    )

    print("Adzuna direct retrieval test")
    print("LLM / OpenAI calls: 0")
    print(f"Query: {criteria.role} | {criteria.location} | {criteria.country_code}")
    print(f"Maximum postings: {args.limit}")
    print("This makes one bounded title search.\n")

    try:
        result = AdzunaClient(
            max_postings=args.limit,
            results_per_page=args.limit,
            max_retries=0,
        ).search_jobs(criteria, stop_after=args.limit)
    except Exception as error:
        # Never print exception text: HTTP/client exceptions can contain request data.
        print(f"Search failed: {type(error).__name__}")
        print("No results were reported. Check local Adzuna credentials and connectivity.")
        return 1

    postings = result.postings
    salary_count = sum(
        posting.salary_min is not None or posting.salary_max is not None
        for posting in postings
    )
    employers = Counter(posting.company for posting in postings)

    print(f"Retrieved unique postings: {len(postings)}")
    print(f"Salary disclosed: {salary_count}/{len(postings)}")
    print(f"Employers represented: {len(employers)}")
    print(f"Collection timestamp (UTC): {datetime.now(timezone.utc).isoformat()}")
    for warning in result.warnings:
        print(f"Warning: {warning}")

    print("\nPOSTINGS")
    for index, posting in enumerate(postings, start=1):
        salary = "Not disclosed"
        if posting.salary_min is not None or posting.salary_max is not None:
            lower = str(posting.salary_min) if posting.salary_min is not None else "?"
            upper = str(posting.salary_max) if posting.salary_max is not None else "?"
            currency = posting.salary_currency or "currency unknown"
            period = posting.salary_period or "period unknown"
            salary = f"{lower}–{upper} {currency} ({period})"

        print(f"\n{index}. {posting.title}")
        print(f"   Employer: {posting.company}")
        print(f"   Location: {posting.location}")
        print(f"   Posted: {posting.posting_date or 'Date unavailable'}")
        print(f"   Salary: {salary}")
        print(f"   Source: {posting.source_url or 'URL unavailable'}")

    print("\nThis is a retrieved sample, not a market-wide estimate.")
    print("No LLM was called. No simulated postings were used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
