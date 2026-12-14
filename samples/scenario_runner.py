"""Run the real LangGraph workflow with local, fictional service fixtures."""

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import socket
from typing import Any
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from agent.cli import run_cli
from agent.graph import create_graph
from schemas import (
    SIMULATED_SOURCE_ATTRIBUTION,
    ConstraintOrigin,
    HiringOutlook,
    MarketBrief,
    MarketRecommendations,
    SearchPlan,
    TitleExpansion,
)
from tools.adzuna_client import AdzunaClient

_FIXED_TODAY = date(2025, 2, 28)
_SAMPLE_LABEL = "SIMULATED DATA — NOT LIVE MARKET RESULTS"


def _record(
    record_id: str,
    title: str,
    employer: str,
    location: str,
    description: str,
    posting_date: str,
    salary_min: int | None = None,
    salary_max: int | None = None,
    salary_currency: str | None = None,
    salary_period: str | None = None,
    salary_is_predicted: bool | None = None,
) -> dict[str, object]:
    return {
        "id": record_id,
        "title": title,
        "company": {"display_name": employer},
        "location": {"display_name": location},
        "description": description,
        "created": f"{posting_date}T12:00:00Z",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": salary_currency,
        "salary_period": salary_period,
        "salary_is_predicted": salary_is_predicted,
    }


@dataclass(frozen=True)
class SampleScenario:
    key: str
    filename: str
    request: str
    role: str
    location: str
    country_code: str
    records: tuple[dict[str, object], ...]
    answers: tuple[str, ...] = ()


_DATA_ANALYST_RECORDS = (
    _record(
        "sim-data-analyst-001",
        "Data Analyst",
        "Fictional Sample Analytics One",
        "Bangalore, Karnataka, India",
        "Fictional posting: use SQL and Python to analyze operational data and "
        "prepare recurring reports.",
        "2025-02-05",
        salary_min=900000,
        salary_max=1200000,
        salary_currency="INR",
        salary_period="annual",
        salary_is_predicted=False,
    ),
    _record(
        "sim-data-analyst-002",
        "Data Analyst",
        "Fictional Sample Insights Two",
        "Bangalore, Karnataka, India",
        "Fictional posting: build dashboards with SQL, Excel, and Power BI and "
        "explain trends to internal teams.",
        "2025-02-12",
        salary_min=1000000,
        salary_max=1400000,
        salary_currency="INR",
        salary_period="annual",
        salary_is_predicted=False,
    ),
    _record(
        "sim-data-analyst-003",
        "Reporting Analyst",
        "Fictional Sample Research Three",
        "Bengaluru, Karnataka, India",
        "Fictional posting: maintain data-quality checks and reports using Excel, "
        "SQL, and Tableau.",
        "2025-02-20",
    ),
    {
        **_record(
            "sim-data-analyst-002",
            "Duplicate Data Analyst",
            "Fictional Duplicate Record",
            "Bangalore, Karnataka, India",
            "This duplicate fixture should not replace the first posting with this ID.",
            "2025-02-12",
        )
    },
)

_ENGINEER_RECORDS = (
    _record(
        "sim-engineer-texas-001",
        "Software Engineer",
        "Fictional Sample Software One",
        "Austin, Texas, United States",
        "Fictional posting: develop Python services, review code with Git, and "
        "support containerized applications with Docker.",
        "2025-02-06",
    ),
    _record(
        "sim-engineer-texas-002",
        "Software Engineer",
        "Fictional Sample Systems Two",
        "Houston, Texas, United States",
        "Fictional posting: build Java services, use PostgreSQL, and maintain "
        "automated tests.",
        "2025-02-14",
    ),
    _record(
        "sim-engineer-texas-003",
        "Software Engineer",
        "Fictional Sample Platform Three",
        "Dallas, Texas, United States",
        "Fictional posting: work with Python, Kubernetes, and Git on internal "
        "software tools.",
        "2025-02-21",
    ),
    {
        **_record(
            "sim-engineer-texas-002",
            "Duplicate Software Engineer",
            "Fictional Duplicate Record",
            "Houston, Texas, United States",
            "This duplicate fixture should not replace the first posting with this ID.",
            "2025-02-14",
        )
    },
)

SCENARIOS = {
    "data_analyst_bangalore": SampleScenario(
        key="data_analyst_bangalore",
        filename="data_analyst_bangalore.md",
        request="Data Analyst, Bangalore",
        role="Data Analyst",
        location="Bangalore",
        country_code="in",
        records=_DATA_ANALYST_RECORDS,
    ),
    "engineer_texas": SampleScenario(
        key="engineer_texas",
        filename="engineer_texas.md",
        request="Engineer, Texas",
        role="Software engineer",
        location="Texas",
        country_code="us",
        records=_ENGINEER_RECORDS,
        answers=("Software", "Statewide"),
    ),
}


@dataclass(frozen=True)
class SampleExecution:
    scenario: SampleScenario
    state: dict[str, Any]
    report: str
    console_messages: tuple[str, ...]
    graph_inputs: tuple[object, ...]
    graph_configs: tuple[dict[str, object], ...]
    api_response_calls: int
    mocked_llm_invocations: dict[str, int]
    http_session_creations: int
    network_connection_attempts: int


class _RecordingGraph:
    """Record CLI invocations while delegating every operation to the real graph."""

    def __init__(self, graph: Any) -> None:
        self.graph = graph
        self.inputs: list[object] = []
        self.configs: list[dict[str, object]] = []
        self.last_state: dict[str, Any] | None = None

    def invoke(self, graph_input: object, *, config: dict[str, object]):
        self.inputs.append(graph_input)
        self.configs.append(config)
        self.last_state = self.graph.invoke(graph_input, config=config)
        return self.last_state


class _FixtureSearchModel:
    """Return a valid tool-call decision for the approved plan, without an LLM."""

    def __init__(self) -> None:
        self.tool_call_count = 0
        self.invocation_count = 0

    def invoke(self, messages):
        self.invocation_count += 1
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Fictional search fixture received.")

        plan = SearchPlan.model_validate_json(messages[-1].content)
        self.tool_call_count += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": plan.model_dump(mode="json"),
                    "id": f"simulated-search-call-{self.tool_call_count}",
                }
            ],
        )


class _FixedStructuredModel:
    def __init__(self, model: "_FixedChatModel", response: object) -> None:
        self.model = model
        self.response = response

    def invoke(self, _messages):
        self.model.invocation_count += 1
        return self.response


class _FixedChatModel:
    def __init__(self, response: object) -> None:
        self.response = response
        self.invocation_count = 0

    def with_structured_output(self, _schema):
        return _FixedStructuredModel(self, self.response)


class _FixtureAdzunaResponses:
    def __init__(self, records: tuple[dict[str, object], ...]) -> None:
        self.records = records
        self.call_count = 0

    def request_json(self, _client, _url: str, _params: dict[str, object]):
        self.call_count += 1
        return {
            "count": len(self.records),
            "results": [dict(record) for record in self.records],
        }


@dataclass
class _OfflineFixtures:
    api_responses: _FixtureAdzunaResponses
    search_model: _FixtureSearchModel
    title_expansion_model: _FixedChatModel
    market_analysis_model: _FixedChatModel
    http_session_factory: Mock
    network_connect: Mock


def _offline_client_init(
    client: AdzunaClient,
    *,
    max_postings: int,
    results_per_page: int,
) -> None:
    """Initialize the real client without credentials or an HTTP session."""
    client._app_id = ""
    client._app_key = ""
    client.max_postings = max_postings
    client.results_per_page = results_per_page
    client.timeout = (3.05, 15.0)
    client.max_retries = 0
    client.backoff_factor = 0.5
    client.max_retry_delay = 30.0
    client._session = None


def _market_brief_for(scenario: SampleScenario) -> MarketBrief:
    return MarketBrief(
        summary=(
            f"This simulated run follows the {scenario.role} request using local "
            "fictional postings. All content and measurements are synthetic and "
            "are not live market results."
        ),
        recommendations=[
            MarketRecommendations(suggested_job_title=scenario.role)
        ],
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason="This placeholder response is replaced by the node's "
            "deterministic evidence-based outlook policy.",
        ),
        source_attribution=SIMULATED_SOURCE_ATTRIBUTION,
        collection_date=None,
    )


def _install_offline_fixtures(
    stack: ExitStack,
    scenario: SampleScenario,
) -> _OfflineFixtures:
    search_model = _FixtureSearchModel()
    title_expansion_model = _FixedChatModel(TitleExpansion(suggested_titles=[]))
    market_analysis_model = _FixedChatModel(_market_brief_for(scenario))
    api_responses = _FixtureAdzunaResponses(scenario.records)
    http_session_factory = Mock(
        side_effect=AssertionError("Offline samples must not create HTTP sessions.")
    )
    network_connect = Mock(
        side_effect=AssertionError("Offline samples must not open network connections.")
    )

    stack.enter_context(
        patch("tools.adzuna_client.requests.Session", http_session_factory)
    )
    stack.enter_context(patch.object(socket.socket, "connect", network_connect))
    stack.enter_context(
        patch(
            "agent.title_expansion.get_chat_model",
            return_value=title_expansion_model,
        )
    )
    stack.enter_context(
        patch(
            "agent.market_analysis.get_chat_model",
            return_value=market_analysis_model,
        )
    )
    stack.enter_context(
        patch(
            "agent.job_search.get_job_search_bound_model",
            return_value=search_model,
        )
    )
    stack.enter_context(
        patch("agent.search_planning._current_date", return_value=_FIXED_TODAY)
    )
    stack.enter_context(
        patch("tools.job_search_tool._live_search_enabled", return_value=True)
    )
    stack.enter_context(
        patch(
            "tools.job_search_tool._search_metadata",
            return_value=(SIMULATED_SOURCE_ATTRIBUTION, None),
        )
    )
    stack.enter_context(
        patch.object(AdzunaClient, "__init__", _offline_client_init)
    )

    def request_fixture_response(
        client: AdzunaClient,
        url: str,
        params: dict[str, object],
    ):
        return api_responses.request_json(client, url, params)

    stack.enter_context(
        patch.object(AdzunaClient, "_request_json", request_fixture_response)
    )
    return _OfflineFixtures(
        api_responses=api_responses,
        search_model=search_model,
        title_expansion_model=title_expansion_model,
        market_analysis_model=market_analysis_model,
        http_session_factory=http_session_factory,
        network_connect=network_connect,
    )


def _input_for_answers(answers: tuple[str, ...]):
    pending_answers = iter(answers)

    def read_answer(_prompt: str) -> str:
        try:
            return next(pending_answers)
        except StopIteration as error:
            raise AssertionError(
                "The graph requested more clarification answers than the fixture provides."
            ) from error

    return read_answer


def _counts(values: dict[str, int]) -> str:
    if not values:
        return "None"
    return ", ".join(f"{name}: {count}" for name, count in values.items())


def _actual_broadening_steps(state: dict[str, Any]) -> list[str]:
    plan_history = state.get("executed_search_plans", [])
    plans = [SearchPlan.model_validate_json(value) for value in plan_history]
    steps: list[str] = []
    relaxable_origins = {
        ConstraintOrigin.PLANNER_DEFAULT,
        ConstraintOrigin.PLANNER_SUGGESTION,
    }

    for previous, current in zip(plans, plans[1:]):
        changes: list[str] = []
        current_terms = {term.casefold() for term in current.search_terms}
        removed_terms = [
            term
            for term, origin in zip(
                previous.search_terms,
                previous.provenance.search_terms,
            )
            if term.casefold() not in current_terms and origin in relaxable_origins
        ]
        if removed_terms:
            changes.append(
                "removed planner-added search term(s): " + ", ".join(removed_terms)
            )

        if (
            previous.date_from is not None
            and previous.provenance.date_from is ConstraintOrigin.PLANNER_DEFAULT
            and (
                current.date_from is None
                or current.date_from < previous.date_from
            )
        ):
            changes.append("removed the planner-default lower date bound (date_from)")

        if changes:
            steps.append("; ".join(changes))

    recorded_retries = state.get("broadening_retries", 0)
    if recorded_retries != len(steps):
        raise ValueError(
            "The broadening retry counter does not match the executed search plans."
        )
    return steps


def _render_sample_report(
    scenario: SampleScenario,
    state: dict[str, Any],
    api_response_calls: int,
    mocked_llm_invocations: dict[str, int],
) -> str:
    criteria = state["validated_criteria"]
    plan = state["search_plan"]
    postings = state["postings"]
    demand = state["demand_analysis"]
    compensation = state["compensation_analysis"]
    skills = state["skills_analysis"]
    broadening_steps = _actual_broadening_steps(state)
    country_name = {"in": "India", "us": "United States"}[criteria.country_code]

    lines = [
        f"# {_SAMPLE_LABEL}",
        "",
          "> Every posting, employer, identifier, and computed result below is "
        "fictional. These outputs are for workflow demonstration only and must "
        "not be interpreted as real vacancy or compensation statistics. "
        "Posting dates are fixed synthetic fixture dates used to test date "
        "handling; they do not represent current or historical live job-market "
        "activity.",
        "",
        "## Scenario",
        f"- Initial request: {scenario.request}",
        f"- Resolved role: {criteria.role}",
        f"- Resolved location: {criteria.location}, {country_name} "
        f"(country code `{criteria.country_code}`)",
        "",
        "## Clarification",
    ]
    questions = state.get("clarification_questions", [])
    answers = state.get("clarification_answers", [])
    if questions:
        lines.extend(
            f"- Question: {question}\n  - Simulated answer: {answer}"
            for question, answer in zip(questions, answers)
        )
    else:
        lines.append("- No clarification was requested.")

    lines.extend(
        [
            "",
            "## Search summary",
            f"- Status: {state['search_status']}",
            f"- Planned titles: {', '.join(plan.title_variants)}",
            f"- Search location: {plan.location}, {country_name}",
            f"- Target: {state['target_postings']} postings; "
            f"reached: {state['target_reached']}",
            f"- Search attempts: {state['search_attempts']}",
            f"- Title-level searches performed: {state['searches_performed']} "
            "(the search tool's per-title query count)",
            f"- Genuine broadening retries: {len(broadening_steps)}",
            "- Actual broadening operation(s):",
        ]
    )
    lines.extend(
        f"  - {step}" for step in broadening_steps
    )
    if not broadening_steps:
        lines.append("  - None; no search constraint or term was broadened.")
    lines.extend(
        [
            f"- Mock API response calls: {api_response_calls}",
            "- Mock LLM invocations: "
            + ", ".join(
                f"{name}={count}" for name, count in mocked_llm_invocations.items()
            ),
            f"- Fixture entries per response (includes a duplicate ID): "
            f"{len(scenario.records)}",
            f"- Unique postings retained for analysis: {len(postings)}",
            "- Search warnings:",
        ]
    )
    warnings = state.get("search_warnings", [])
    lines.extend(f"  - {warning}" for warning in warnings)
    if not warnings:
        lines.append("  - None")

    lines.extend(
        [
            "",
            "## Computed analysis results",
            f"- Unique postings: {demand['posting_count']}",
            f"- Counts by title: {_counts(demand['title_counts'])}",
            f"- Counts by posting location: {_counts(demand['location_counts'])}",
            f"- Counts by fictional employer: {_counts(demand['employer_counts'])}",
            f"- Salary disclosure: {compensation.salary_disclosed_postings}/"
            f"{compensation.total_postings} postings "
            f"({compensation.disclosure_rate_percent}%).",
            "- Comparable salary distributions:",
        ]
    )
    if compensation.salary_distributions:
        lines.extend(
            f"  - {group.currency} {group.period}: median {group.median}; "
            f"p25-p75 {group.p25}-{group.p75} "
            f"(n={group.sample_count}, predicted={group.salary_is_predicted})"
            for group in compensation.salary_distributions
        )
    else:
        lines.append("  - None; fixture postings contain no comparable salary data.")
    lines.extend(
        f"  - Compensation limitation: {limitation}"
        for limitation in compensation.limitations
    )
    lines.append(
        f"- Skill denominator: {skills.description_posting_count} postings "
        "with nonempty descriptions."
    )
    if skills.skills:
        lines.extend(
            f"  - {skill.skill}: {skill.posting_count} postings "
            f"({skill.prevalence_percent}%)"
            for skill in skills.skills
        )
    else:
        lines.append("  - No lexicon skills were detected.")
    lines.extend(f"  - Skill limitation: {limitation}" for limitation in skills.limitations)
    lines.extend(
        [
            "",
            "## Final market brief",
            "",
            state["markdown_output"],
            "",
            "## Structured MarketBrief JSON",
            "",
            "```json",
            state["json_output"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_sample_scenario(scenario_key: str) -> SampleExecution:
    """Execute one complete scenario using the real graph and offline fixtures."""
    try:
        scenario = SCENARIOS[scenario_key]
    except KeyError as error:
        raise ValueError(f"Unknown sample scenario: {scenario_key}") from error

    thread_id = f"sample-{scenario.key}"
    console_messages: list[str] = []

    with ExitStack() as stack:
        fixtures = _install_offline_fixtures(stack, scenario)
        graph = create_graph()
        recording_graph = _RecordingGraph(graph)
        exit_code = run_cli(
            scenario.request,
            input_fn=_input_for_answers(scenario.answers),
            output_fn=console_messages.append,
            graph_factory=lambda: recording_graph,
            thread_id=thread_id,
        )
        if exit_code != 0:
            raise RuntimeError(
                f"The simulated {scenario.key} graph workflow did not complete."
            )
        state = recording_graph.last_state
        if state is None:
            raise RuntimeError("The simulated graph did not return its final state.")
        report = _render_sample_report(
            scenario,
            state,
            fixtures.api_responses.call_count,
            {
                "search": fixtures.search_model.invocation_count,
                "title_expansion": fixtures.title_expansion_model.invocation_count,
                "market_analysis": fixtures.market_analysis_model.invocation_count,
            },
        )

    mocked_llm_invocations = {
        "search": fixtures.search_model.invocation_count,
        "title_expansion": fixtures.title_expansion_model.invocation_count,
        "market_analysis": fixtures.market_analysis_model.invocation_count,
    }
    return SampleExecution(
        scenario=scenario,
        state=state,
        report=report,
        console_messages=tuple(console_messages),
        graph_inputs=tuple(recording_graph.inputs),
        graph_configs=tuple(recording_graph.configs),
        api_response_calls=fixtures.api_responses.call_count,
        mocked_llm_invocations=mocked_llm_invocations,
        http_session_creations=fixtures.http_session_factory.call_count,
        network_connection_attempts=fixtures.network_connect.call_count,
    )


def write_sample_output(scenario_key: str) -> Path:
    """Run a scenario and write its deterministic Markdown artifact."""
    execution = run_sample_scenario(scenario_key)
    output_path = Path(__file__).with_name(execution.scenario.filename)
    output_path.write_text(execution.report, encoding="utf-8")
    print(f"{_SAMPLE_LABEL}")
    print(f"Saved simulated output: {output_path}")
    print(
        f"Unique postings analyzed: {len(execution.state['postings'])}; "
        f"search attempts: {execution.state['search_attempts']}."
    )
    return output_path
