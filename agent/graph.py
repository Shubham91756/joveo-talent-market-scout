"""LangGraph workflow for intake, clarification, search, and market analysis."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agent.clarification import clarification_node
from agent.criteria_resolution import criteria_resolution_node
from agent.intake import intake_node
from agent.job_search import (
    broaden_search_node,
    finalize_search_node,
    search_node,
)
from agent.market_analysis import market_analysis_node
from agent.search_broadening import plan_search_broadening
from agent.search_planning import search_planning_node
from agent.state import MAX_SEARCH_BROADENING_RETRIES, AgentState, merge_postings

_CHECKPOINT_ALLOWED_MSGPACK_MODULES = [
    ("schemas.brief", "CompensationAnalysis"),
    ("schemas.brief", "HiringOutlook"),
    ("schemas.brief", "MarketBrief"),
    ("schemas.brief", "MarketInsight"),
    ("schemas.brief", "MarketRecommendations"),
    ("schemas.brief", "RunNotes"),
    ("schemas.brief", "SalaryBand"),
    ("schemas.brief", "SalaryDistribution"),
    ("schemas.brief", "SkillPrevalence"),
    ("schemas.brief", "SkillsAnalysis"),
    ("schemas.job", "JobSearchCriteria"),
    ("schemas.job", "NormalizedJobPosting"),
    ("schemas.provenance", "ConstraintOrigin"),
    ("schemas.provenance", "JobSearchCriteriaProvenance"),
    ("schemas.provenance", "SearchPlanProvenance"),
    ("schemas.search_plan", "SearchPlan"),
    ("schemas.title_expansion", "TitleExpansion"),
]


def _route_after_intake(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    if state.get("clarification_required"):
        return "clarification"
    return "planning"


def _route_after_clarification(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    if state.get("clarification_complete"):
        return "criteria_resolution"
    return "end"


def _route_after_criteria_resolution(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    if state.get("validated_criteria") is not None:
        return "planning"
    return "end"


def _route_after_planning(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    return "job_search"


def _route_after_job_search(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    if (
        state.get("search_status") != "completed"
    ):
        return "end"

    plan = state.get("search_plan")
    if state.get("target_reached") is True:
        return "finalize"
    if state.get("broadening_retries", 0) >= MAX_SEARCH_BROADENING_RETRIES:
        return "finalize"
    if plan is None:
        return "finalize"

    decision = plan_search_broadening(
        current_search_plan=plan,
        collected_postings=len(merge_postings([], state.get("postings"))),
        target_postings=plan.target_postings,
        retry_count=state.get("broadening_retries", 0),
    )
    if not decision.should_broaden or decision.updated_search_plan is None:
        return "finalize"
    if decision.updated_search_plan.model_dump_json() in state.get(
        "executed_search_plans", []
    ):
        return "finalize"
    return "broaden"


def _route_after_broadening(state: AgentState) -> str:
    if state.get("workflow_status") == "failed":
        return "end"
    return "job_search"


def _route_after_search_finalization(state: AgentState) -> str:
    if (
        state.get("search_status") == "completed"
        and state.get("data_status") == "sufficient"
        and state.get("postings")
    ):
        return "market_analysis"
    return "end"


def create_graph():
    """Create the workflow with in-memory checkpointing.

    Resume an interrupted run by invoking this same graph with
    ``Command(resume=...)`` and the same ``configurable.thread_id``.
    """
    builder = StateGraph(AgentState)
    builder.add_node("intake", intake_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("criteria_resolution", criteria_resolution_node)
    builder.add_node("planning", search_planning_node)
    builder.add_node("job_search", search_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("finalize_search", finalize_search_node)
    builder.add_node("market_analysis", market_analysis_node)
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        _route_after_intake,
        {
            "clarification": "clarification",
            "planning": "planning",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "clarification",
        _route_after_clarification,
        {
            "criteria_resolution": "criteria_resolution",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "criteria_resolution",
        _route_after_criteria_resolution,
        {
            "planning": "planning",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "planning",
        _route_after_planning,
        {
            "job_search": "job_search",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "job_search",
        _route_after_job_search,
        {
            "broaden": "broaden_search",
            "finalize": "finalize_search",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "broaden_search",
        _route_after_broadening,
        {
            "job_search": "job_search",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "finalize_search",
        _route_after_search_finalization,
        {
            "market_analysis": "market_analysis",
            "end": END,
        },
    )
    builder.add_edge("market_analysis", END)
    checkpointer = InMemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=_CHECKPOINT_ALLOWED_MSGPACK_MODULES
        )
    )
    return builder.compile(checkpointer=checkpointer)
