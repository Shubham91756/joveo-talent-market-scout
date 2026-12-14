"""Typed state shared by Talent Market Scout workflow nodes.

All keys are optional so nodes can return partial updates. The graph entrypoint
should set ``original_user_request``; nodes must enforce the exported limits.
"""

from datetime import date
from typing import Annotated, Literal, TypedDict

from schemas import (
    CompensationAnalysis,
    JobSearchCriteria,
    MAX_POSTINGS_PER_ANALYSIS_BATCH,
    MarketBrief,
    NormalizedJobPosting,
    RunNotes,
    SearchPlan,
    SkillsAnalysis,
)

MAX_CLARIFICATION_QUESTIONS = 3
MAX_SEARCH_BROADENING_RETRIES = 2


def merge_postings(
    current: list[NormalizedJobPosting] | None,
    update: list[NormalizedJobPosting] | None,
) -> list[NormalizedJobPosting]:
    """Append new postings while preserving the first occurrence of each job ID."""
    merged: list[NormalizedJobPosting] = []
    seen_job_ids: set[str] = set()
    for batch in (current or [], update or []):
        for posting in batch:
            if posting.job_id not in seen_job_ids:
                merged.append(posting)
                seen_job_ids.add(posting.job_id)
    return merged


def merge_search_warnings(
    current: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """Append warnings without repeating identical messages."""
    merged: list[str] = []
    seen_warnings: set[str] = set()
    for batch in (current or [], update or []):
        for warning in batch:
            if warning not in seen_warnings:
                merged.append(warning)
                seen_warnings.add(warning)
    return merged


WorkflowStatus = Literal[
    "initial",
    "clarifying",
    "planning",
    "search_planned",
    "searching",
    "search_completed",
    "analyzing",
    "completed",
    "failed",
]
DataStatus = Literal["unknown", "sufficient", "insufficient"]
SearchStatus = Literal["disabled", "completed", "failed"]


class DemandVolumeAnalysis(TypedDict, total=False):
    """Deterministic posting-volume counts used to describe demand."""

    posting_count: int
    title_counts: dict[str, int]
    location_counts: dict[str, int]
    employer_counts: dict[str, int]
    posting_date_counts: dict[str, int]


class AnalysisBatchInfo(TypedDict, total=False):
    """Progress information for analysing bounded posting batches."""

    total_postings: int
    batch_size: int
    total_batches: int
    completed_batches: list[int]
    current_batch: int | None


class SanitizedErrorInfo(TypedDict, total=False):
    """Safe error details; never store exception text containing credentials."""

    code: str
    message: str
    retryable: bool


class AgentState(TypedDict, total=False):
    """State shape for one Talent Market Scout workflow run."""

    original_user_request: str
    validated_criteria: JobSearchCriteria

    clarification_required: bool
    clarification_questions: list[str]
    clarification_answers: list[str]
    clarification_complete: bool

    search_plan: SearchPlan

    postings: Annotated[list[NormalizedJobPosting], merge_postings]
    source_attribution: str
    collection_date: date | None
    skipped_count: int
    search_warnings: Annotated[list[str], merge_search_warnings]
    search_status: SearchStatus
    searches_performed: int
    search_attempts: int
    target_postings: int
    target_reached: bool
    broadening_retries: int
    executed_search_plans: list[str]

    demand_analysis: DemandVolumeAnalysis
    compensation_analysis: CompensationAnalysis
    skills_analysis: SkillsAnalysis
    analysis_batch: AnalysisBatchInfo

    market_brief: MarketBrief
    json_output: str
    markdown_output: str
    run_notes: RunNotes
    assumptions: list[str]

    workflow_status: WorkflowStatus
    data_status: DataStatus
    error: SanitizedErrorInfo
