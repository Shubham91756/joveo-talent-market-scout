"""LangGraph nodes for one model-directed search attempt and broadening."""

import json
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException
from pydantic import ValidationError

from agent.search_broadening import plan_search_broadening
from agent.state import (
    MAX_SEARCH_BROADENING_RETRIES,
    AgentState,
    merge_postings,
    merge_search_warnings,
)
from schemas import (
    ADZUNA_SOURCE_ATTRIBUTION,
    MAX_TARGET_POSTINGS,
    NormalizedJobPosting,
    SearchPlan,
    SIMULATED_SOURCE_ATTRIBUTION,
)
from tools.job_search_tool import search_jobs
from utils.llm import get_job_search_bound_model

_SEARCH_TOOL_NAME = "search_jobs"
_SEARCH_MODEL_INSTRUCTIONS = (
    "Use the search_jobs tool exactly once with the complete, unchanged SearchPlan "
    "provided by the user. Do not alter titles, location, dates, target, search "
    "terms, or provenance. The tool performs the actual jobs API search."
)
_INCOMPLETE_RESULTS_WARNING = (
    "Search results are incomplete: collected {collected_count} of "
    "{target_count} unique requested postings."
)
_NO_RESULTS_WARNING = (
    "No matching postings were found under the permitted search constraints."
)


class _InvalidSearchToolCall(Exception):
    """A model response did not contain exactly one approved search invocation."""


def _failure(
    code: str,
    message: str,
    context: AgentState | None = None,
) -> AgentState:
    failure: AgentState = dict(context or {})
    failure.update({
        "workflow_status": "failed",
        "search_status": "failed",
        "error": {
            "code": code,
            "message": message,
            "retryable": False,
        },
    })
    return failure


def _validated_postings(value: Any) -> list[NormalizedJobPosting] | None:
    if not isinstance(value, list):
        return None
    try:
        return [NormalizedJobPosting.model_validate(item) for item in value]
    except (ValidationError, TypeError, ValueError):
        return None


def _non_negative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validated_plan(raw_plan: Any) -> SearchPlan | None:
    if not isinstance(raw_plan, SearchPlan):
        return None
    try:
        return SearchPlan.model_validate(raw_plan.model_dump(mode="python"))
    except (ValidationError, TypeError, ValueError):
        return None


def _search_context(
    *,
    plan: SearchPlan,
    postings: list[NormalizedJobPosting],
    warnings: list[str],
    skipped_count: int,
    searches_performed: int,
    search_attempts: int,
    broadening_retries: int,
    executed_search_plans: list[str],
    source_metadata: tuple[str, date | None] | None,
) -> AgentState:
    unique_postings = merge_postings([], postings)
    context: AgentState = {
        "search_plan": plan,
        "postings": unique_postings,
        "search_warnings": warnings,
        "skipped_count": skipped_count,
        "searches_performed": searches_performed,
        "search_attempts": search_attempts,
        "target_postings": plan.target_postings,
        "target_reached": len(unique_postings) >= plan.target_postings,
        "broadening_retries": broadening_retries,
        "executed_search_plans": executed_search_plans,
    }
    if source_metadata is not None:
        context["source_attribution"] = source_metadata[0]
        context["collection_date"] = source_metadata[1]
    return context


def _model_directed_search(plan: SearchPlan) -> dict[str, Any]:
    """Ask the bound model for a validated tool call, execute it, and return results."""
    plan_json = plan.model_dump_json()
    messages = [
        SystemMessage(content=_SEARCH_MODEL_INSTRUCTIONS),
        HumanMessage(content=plan_json),
    ]
    model = get_job_search_bound_model()
    response = model.invoke(messages)
    if not isinstance(response, AIMessage):
        raise _InvalidSearchToolCall

    calls = response.tool_calls
    if response.invalid_tool_calls or len(calls) != 1:
        raise _InvalidSearchToolCall
    call = calls[0]
    call_id = call.get("id")
    call_args = call.get("args")
    if (
        call.get("name") != _SEARCH_TOOL_NAME
        or not isinstance(call_id, str)
        or not call_id
        or not isinstance(call_args, dict)
    ):
        raise _InvalidSearchToolCall

    try:
        validated_call_plan = SearchPlan.model_validate(call_args)
    except (ValidationError, TypeError, ValueError):
        raise _InvalidSearchToolCall from None
    if validated_call_plan != plan:
        raise _InvalidSearchToolCall

    result = search_jobs.invoke(validated_call_plan.model_dump(mode="json"))
    tool_message = ToolMessage(
        content=json.dumps(result),
        tool_call_id=call_id,
    )
    try:
        final_response = model.invoke([*messages, response, tool_message])
    except Exception:
        final_response = None

    if not isinstance(result, dict):
        return result
    if not isinstance(final_response, AIMessage) or (
        final_response.tool_calls or final_response.invalid_tool_calls
    ):
        result = dict(result)
        result["warnings"] = merge_search_warnings(
            result.get("warnings", []),
            [
                "The model did not complete its post-search response; "
                "the validated job-search results were retained."
            ],
        )
    return result


def _validated_search_result(
    result: Any,
    plan: SearchPlan,
) -> tuple[
    str,
    list[NormalizedJobPosting],
    list[str],
    int,
    int,
    str | None,
    date | None,
] | None:
    if not isinstance(result, dict):
        return None
    status = result.get("status")
    postings = _validated_postings(result.get("postings"))
    warnings = result.get("warnings")
    skipped_count = result.get("skipped_count")
    searches_performed = result.get("searches_performed")
    target_postings = result.get("target_postings")
    target_reached = result.get("target_reached")
    postings_count = result.get("postings_count")
    source_attribution: str | None = None
    collection_date: date | None = None
    has_source_metadata = (
        "source_attribution" in result or "collection_date" in result
    )
    if has_source_metadata:
        raw_attribution = result.get("source_attribution")
        raw_collection_date = result.get("collection_date")
        if (
            "source_attribution" not in result
            or "collection_date" not in result
            or not isinstance(raw_attribution, str)
            or not raw_attribution.strip()
        ):
            return None
        source_attribution = raw_attribution.strip()
        if raw_collection_date is not None:
            if not isinstance(raw_collection_date, str):
                return None
            try:
                collection_date = date.fromisoformat(raw_collection_date)
            except ValueError:
                return None
            if collection_date.isoformat() != raw_collection_date:
                return None
        if (
            source_attribution == ADZUNA_SOURCE_ATTRIBUTION
            and collection_date is None
        ):
            return None
        if (
            source_attribution == SIMULATED_SOURCE_ATTRIBUTION
            and collection_date is not None
        ):
            return None
    if (
        not isinstance(status, str)
        or status not in {"disabled", "success"}
        or postings is None
        or not _non_negative_integer(postings_count)
        or postings_count != len(postings)
        or not isinstance(warnings, list)
        or any(not isinstance(warning, str) for warning in warnings)
        or not _non_negative_integer(skipped_count)
        or not _non_negative_integer(searches_performed)
        or not _non_negative_integer(target_postings)
        or target_postings != plan.target_postings
        or not isinstance(target_reached, bool)
        or postings_count > plan.target_postings
    ):
        return None

    if status == "disabled":
        if (
            postings
            or skipped_count != 0
            or searches_performed != 0
            or target_reached
            or has_source_metadata
        ):
            return None
    elif (
        searches_performed == 0
        or searches_performed > len(plan.title_variants)
        or skipped_count > searches_performed * MAX_TARGET_POSTINGS
        or target_reached != (postings_count == plan.target_postings)
    ):
        return None
    return (
        status,
        postings,
        warnings,
        skipped_count,
        searches_performed,
        source_attribution,
        collection_date,
    )


def search_node(state: AgentState) -> AgentState:
    """Execute one search attempt chosen by a model tool call."""
    plan = _validated_plan(state.get("search_plan"))
    if plan is None:
        return _failure(
            "invalid_search_plan",
            "A valid SearchPlan is required before searching.",
        )

    collected = merge_postings([], state.get("postings"))
    warnings = merge_search_warnings([], state.get("search_warnings"))
    skipped_total = state.get("skipped_count", 0)
    searches_total = state.get("searches_performed", 0)
    attempts_total = state.get("search_attempts", 0)
    retry_count = state.get("broadening_retries", 0)
    plan_history = state.get("executed_search_plans", [])
    source_metadata: tuple[str, date | None] | None = None
    if "collection_date" in state and "source_attribution" not in state:
        return _failure(
            "invalid_search_state",
            "Search source metadata is invalid.",
            {
                "postings": collected,
                "search_warnings": warnings,
                "search_attempts": attempts_total,
                "broadening_retries": retry_count,
            },
        )
    if "source_attribution" in state:
        raw_attribution = state.get("source_attribution")
        raw_collection_date = state.get("collection_date")
        if (
            not isinstance(raw_attribution, str)
            or not raw_attribution.strip()
            or (
                raw_collection_date is not None
                and not isinstance(raw_collection_date, date)
            )
            or (
                raw_attribution == ADZUNA_SOURCE_ATTRIBUTION
                and raw_collection_date is None
            )
            or (
                raw_attribution == SIMULATED_SOURCE_ATTRIBUTION
                and raw_collection_date is not None
            )
        ):
            return _failure(
                "invalid_search_state",
                "Search source metadata is invalid.",
                {
                    "postings": collected,
                    "search_warnings": warnings,
                    "search_attempts": attempts_total,
                    "broadening_retries": retry_count,
                },
            )
        source_metadata = (raw_attribution.strip(), raw_collection_date)
    if (
        not _non_negative_integer(skipped_total)
        or not _non_negative_integer(searches_total)
        or not _non_negative_integer(attempts_total)
        or not _non_negative_integer(retry_count)
        or retry_count > MAX_SEARCH_BROADENING_RETRIES
        or not isinstance(plan_history, list)
        or any(not isinstance(signature, str) for signature in plan_history)
    ):
        return _failure(
            "invalid_search_state",
            "Search state counters are invalid or exceed the configured retry limit.",
            {
                "postings": collected,
                "search_warnings": warnings,
                "search_attempts": attempts_total,
                "broadening_retries": retry_count,
            },
        )

    plan_signature = plan.model_dump_json()
    context = _search_context(
        plan=plan,
        postings=collected,
        warnings=warnings,
        skipped_count=skipped_total,
        searches_performed=searches_total,
        search_attempts=attempts_total,
        broadening_retries=retry_count,
        executed_search_plans=plan_history,
        source_metadata=source_metadata,
    )
    if len(collected) >= plan.target_postings:
        context.update({
            "search_status": "completed",
            "data_status": "sufficient",
            "workflow_status": "searching",
        })
        return context

    if plan_signature in plan_history:
        context.update({
            "search_status": "completed",
            "data_status": "sufficient" if collected else "insufficient",
            "workflow_status": "searching",
            "search_warnings": merge_search_warnings(
                warnings,
                ["A repeated SearchPlan was skipped to prevent duplicate searches."],
            ),
        })
        return context

    plan_history = [*plan_history, plan_signature]
    attempts_total += 1
    context = _search_context(
        plan=plan,
        postings=collected,
        warnings=warnings,
        skipped_count=skipped_total,
        searches_performed=searches_total,
        search_attempts=attempts_total,
        broadening_retries=retry_count,
        executed_search_plans=plan_history,
        source_metadata=source_metadata,
    )

    try:
        raw_result = _model_directed_search(plan)
    except _InvalidSearchToolCall:
        return _failure(
            "invalid_search_tool_call",
            "The model did not provide a valid job-search tool call.",
            context,
        )
    except ToolException:
        return _failure(
            "job_search_failed",
            "The job search could not be completed.",
            context,
        )
    except Exception:
        return _failure(
            "job_search_failed",
            "The job search could not be completed.",
            context,
        )

    validated_result = _validated_search_result(raw_result, plan)
    if validated_result is None:
        return _failure(
            "invalid_search_result",
            "The job-search result did not match the expected format.",
            context,
        )

    (
        status,
        attempt_postings,
        attempt_warnings,
        skipped,
        searches,
        attempt_source_attribution,
        attempt_collection_date,
    ) = validated_result
    warnings = merge_search_warnings(warnings, attempt_warnings)
    if attempt_source_attribution is not None:
        source_metadata = (
            attempt_source_attribution,
            attempt_collection_date,
        )
    if status == "disabled":
        update = _search_context(
            plan=plan,
            postings=collected,
            warnings=warnings,
            skipped_count=skipped_total,
            searches_performed=searches_total,
            search_attempts=attempts_total,
            broadening_retries=retry_count,
            executed_search_plans=plan_history,
            source_metadata=source_metadata,
        )
        update.update({
            "search_status": "disabled",
            "workflow_status": "search_planned",
        })
        if not collected:
            update.pop("postings", None)
        return update

    collected = merge_postings(collected, attempt_postings)
    skipped_total += skipped
    searches_total += searches
    update = _search_context(
        plan=plan,
        postings=collected,
        warnings=warnings,
        skipped_count=skipped_total,
        searches_performed=searches_total,
        search_attempts=attempts_total,
        broadening_retries=retry_count,
        executed_search_plans=plan_history,
        source_metadata=source_metadata,
    )
    update.update({
        "search_status": "completed",
        "data_status": "sufficient" if collected else "insufficient",
        "workflow_status": "searching",
    })
    return update


def broaden_search_node(state: AgentState) -> AgentState:
    """Apply one provenance-approved broadening step before the next attempt."""
    plan = _validated_plan(state.get("search_plan"))
    retries = state.get("broadening_retries", 0)
    if plan is None or not _non_negative_integer(retries):
        return _failure(
            "invalid_search_plan",
            "The search plan could not be safely broadened.",
            state,
        )
    try:
        decision = plan_search_broadening(
            current_search_plan=plan,
            collected_postings=len(merge_postings([], state.get("postings"))),
            target_postings=plan.target_postings,
            retry_count=retries,
        )
    except (ValidationError, TypeError, ValueError):
        return _failure(
            "invalid_search_plan",
            "The search plan could not be safely broadened.",
            state,
        )
    if not decision.should_broaden or decision.updated_search_plan is None:
        return _failure(
            "invalid_search_plan",
            "No approved search broadening step is available.",
            state,
        )

    updated_signature = decision.updated_search_plan.model_dump_json()
    plan_history = state.get("executed_search_plans", [])
    if updated_signature in plan_history:
        return {
            "workflow_status": "searching",
            "search_warnings": merge_search_warnings(
                [],
                ["A repeated SearchPlan was skipped to prevent duplicate searches."],
            ),
        }
    return {
        "search_plan": decision.updated_search_plan,
        "broadening_retries": decision.retry_count,
        "search_warnings": decision.warnings,
        "workflow_status": "searching",
    }


def finalize_search_node(state: AgentState) -> AgentState:
    """Finalize search status and disclose incomplete or empty results."""
    plan = _validated_plan(state.get("search_plan"))
    if plan is None:
        return _failure(
            "invalid_search_plan",
            "A valid SearchPlan is required to finalize search results.",
            state,
        )

    postings = merge_postings([], state.get("postings"))
    warnings = merge_search_warnings([], state.get("search_warnings"))
    reached = len(postings) >= plan.target_postings
    if not reached:
        try:
            decision = plan_search_broadening(
                current_search_plan=plan,
                collected_postings=len(postings),
                target_postings=plan.target_postings,
                retry_count=state.get("broadening_retries", 0),
            )
        except (ValidationError, TypeError, ValueError):
            return _failure(
                "invalid_search_plan",
                "The search plan could not be safely finalized.",
                state,
            )
        warnings = merge_search_warnings(warnings, decision.warnings)
        if (
            decision.should_broaden
            and decision.updated_search_plan is not None
            and decision.updated_search_plan.model_dump_json()
            in state.get("executed_search_plans", [])
        ):
            warnings = merge_search_warnings(
                warnings,
                ["A repeated SearchPlan was skipped to prevent duplicate searches."],
            )
        if postings:
            warnings = merge_search_warnings(
                warnings,
                [
                    _INCOMPLETE_RESULTS_WARNING.format(
                        collected_count=len(postings),
                        target_count=plan.target_postings,
                    )
                ],
            )
        else:
            warnings = merge_search_warnings(warnings, [_NO_RESULTS_WARNING])

    return {
        "postings": postings,
        "search_warnings": warnings,
        "search_status": "completed",
        "target_postings": plan.target_postings,
        "target_reached": reached,
        "data_status": "sufficient" if postings else "insufficient",
        "workflow_status": "search_completed" if postings else "completed",
    }
