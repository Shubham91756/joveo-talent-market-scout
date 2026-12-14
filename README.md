# Joveo Talent Market Scout Agent

## Overview

The Joveo Talent Market Scout Agent is a Python command-line application that
turns a natural-language hiring request into a bounded job search and an
evidence-based market brief. It uses LangGraph to coordinate intake,
clarification, search planning, model-directed job-search tool calls, and
market analysis.

The workflow keeps the brief grounded in the fetched postings. It does not
treat job-posting counts as a measure of the entire labor market, candidate
supply, applicant volume, or time-to-fill.

## Problem and objectives

Hiring teams need a concise view of the roles, locations, disclosed
compensation, and requested skills represented in available job postings. The
agent is designed to:

- Convert an initial request into validated search criteria.
- Ask for missing or ambiguous information before searching.
- Keep user-provided constraints distinct from planner defaults and
  suggestions.
- Search within explicit volume and retry limits.
- Summarize the observed posting sample using structured, validated output.
- Report incomplete evidence and known limitations rather than inventing data.

## Key features

- **LangGraph workflow:** Runs intake, clarification, criteria resolution,
  search planning, job search, search finalization, and market analysis as
  separate graph nodes.
- **Human-in-the-loop clarification:** Pauses for missing or ambiguous
  criteria, displays questions in the CLI, and resumes the same graph thread
  with the supplied answers.
- **Structured criteria and planning:** Pydantic models validate role,
  location, country, optional seniority, employment type, work preference,
  salary currency/period, search terms, and search-plan provenance.
- **Model-directed tool calling:** The configured chat model is bound to the
  `search_jobs` LangChain tool. The search node validates the model-issued call
  against the approved `SearchPlan` before invoking the tool.
- **Bounded broadening and deduplication:** The graph can make at most two
  provenance-approved broadening retries. Results and warnings are merged
  without duplicate job IDs or repeated warnings. User-explicit constraints
  are preserved.
- **Evidence-based market analysis:** Computes posting counts by title,
  location, employer, and date; comparable compensation distributions; and
  lexicon-based skill prevalence.
- **Structured and readable output:** Produces a validated `MarketBrief`,
  JSON serialized from that model in graph state, and readable Markdown.
  The CLI displays the Markdown brief. Successful Adzuna searches include the
  required source attribution and UTC collection date in both outputs;
  simulated runs identify their fictional fixtures and have no Adzuna
  collection date.
- **Safe empty and error outcomes:** Disabled, failed, and zero-posting
  searches do not produce a fabricated brief. Workflow errors shown by the CLI
  do not include exception details.

## Architecture

```mermaid
flowchart TD
    Start([START]) --> Intake
    Intake -->|Clear criteria| Planning
    Intake -->|Clarification needed| Clarification
    Intake -->|Invalid request| End([END])
    Clarification -->|Answers collected| CriteriaResolution
    Clarification -->|Failed or unresolved| End
    CriteriaResolution -->|Validated criteria| Planning
    CriteriaResolution -->|Failed| End
    Planning -->|Valid SearchPlan| JobSearch
    Planning -->|Failed| End
    JobSearch -->|Approved retry available| BroadenSearch
    BroadenSearch -->|Updated plan| JobSearch
    JobSearch -->|Target reached, retry limit, or no safe change| FinalizeSearch
    JobSearch -->|Disabled or failed| End
    FinalizeSearch -->|Completed with postings| MarketAnalysis
    FinalizeSearch -->|Zero postings| End
    MarketAnalysis --> End
```

`Clarification` uses LangGraph's interrupt/resume mechanism. The graph is
compiled with an in-memory checkpointer; a paused run must be resumed using the
same graph instance and `thread_id`. The CLI does this within a single run.
Checkpoint state is not persisted across process restarts.

## Technology stack

- Python 3.11 or newer (the project has been run with Python 3.12).
- LangGraph for graph orchestration, conditional routing, and interrupts.
- LangChain and `langchain-openai` for model calls and the job-search tool.
- Pydantic v2 for validated criteria, search plans, postings, and briefs.
- Requests for the Adzuna HTTP client.
- `python-dotenv` for optional local `.env` configuration.
- pytest for automated tests.

The repository includes a pinned `requirements.txt` for reproducible dependency installation. There is no `pyproject.toml` or packaged installer.

## Project structure

```text
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── WRITEUP.md
├── agent/
│   ├── clarification.py
│   ├── cli.py
│   ├── criteria_resolution.py
│   ├── graph.py
│   ├── intake.py
│   ├── job_search.py
│   ├── market_analysis.py
│   ├── search_broadening.py
│   ├── search_planning.py
│   ├── state.py
│   └── title_expansion.py
├── analysis/
│   ├── metrics.py
│   └── skills.py
├── samples/
│   ├── __init__.py
│   ├── data_analyst_bangalore.md
│   ├── engineer_texas.md
│   ├── run_data_analyst_bangalore.py
│   ├── run_engineer_texas.py
│   └── scenario_runner.py
├── schemas/
│   ├── __init__.py
│   ├── brief.py
│   ├── job.py
│   ├── provenance.py
│   ├── search_plan.py
│   └── title_expansion.py
├── tests/
│   ├── test_adzuna_client.py
│   ├── test_agent_state.py
│   ├── test_analysis.py
│   ├── test_clarification.py
│   ├── test_cli.py
│   ├── test_criteria_resolution.py
│   ├── test_graph.py
│   ├── test_intake.py
│   ├── test_job_search_node.py
│   ├── test_job_search_tool.py
│   ├── test_market_analysis_node.py
│   ├── test_provenance.py
│   ├── test_schemas.py
│   ├── test_search_broadening.py
│   ├── test_search_plan.py
│   ├── test_search_planning.py
│   ├── test_samples.py
│   └── test_title_expansion.py
├── tools/
│   ├── adzuna_client.py
│   └── job_search_tool.py
└── utils/
    └── llm.py
```

## Prerequisites

- Python 3.11 or newer.
- An OpenAI API key for the model calls used by the search workflow and market
  analysis.
- Adzuna credentials only if live search is explicitly enabled and you are
  authorized to use the service.

## Installation

### macOS and Linux

From the project root:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
```

### Windows PowerShell

From the project root:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install langgraph langchain langchain-openai "pydantic>=2,<3" python-dotenv requests pytest
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

If PowerShell prevents virtual-environment activation, follow your
organization's approved Python environment policy rather than changing
machine-wide execution settings.

## Environment configuration

The tracked [.env.example](.env.example) contains the supported variable names
with blank credential values. Copy it to `.env` and configure credentials
locally. The `.gitignore` excludes `.env` and other `.env.*` files while
allowing `.env.example`; do not commit secrets or paste them into terminal
output.

| Variable | Required? | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Required for model-driven workflow calls | Authenticates model calls for search-tool selection and structured market interpretation. |
| `LLM_MODEL` | Optional | Selects the chat model. Defaults to `gpt-4.1-mini`. |
| `ADZUNA_LIVE_SEARCH_ENABLED` | Optional; defaults to `false` | Must be `true` to permit the Adzuna client to make search requests. |
| `ADZUNA_APP_ID` | Required only when live Adzuna search is enabled | Adzuna application identifier. |
| `ADZUNA_APP_KEY` | Required only when live Adzuna search is enabled | Adzuna application credential. |

Even with Adzuna search disabled, running the CLI still uses the configured
language model to request the job-search tool call. Disabled mode prevents
Adzuna searches; it does not disable model calls. With the default
`ADZUNA_LIVE_SEARCH_ENABLED=false`, the tool returns a disabled status without
requesting postings, and the CLI explains that no market brief was generated.

Do not enable live Adzuna search unless you have valid credentials and
authorization to use the service. A separate controlled Adzuna API request for
Data Analyst jobs in Bangalore, India returned HTTP 200 with five raw records;
local 30-day filtering retained two unique postings, neither with salary
bounds. This validated one API request only, not the complete agent workflow.

A subsequent controlled end-to-end agent attempt could not complete because
the OpenAI API account returned HTTP 429 with error code
`credit_balance_exhausted` on the model request. The search tool was not
invoked in that attempt, so it did not validate live tool calling or end-to-end
retrieval. The issue was API account credit availability; no code-level cause
was established. The full live workflow therefore remains unverified. The
standalone Adzuna test and this failed model request are distinct tests.

## Running the CLI

Run these commands from the project root with the virtual environment active:

```bash
# Prompt interactively for a natural-language request
python -m agent.cli

# Supply the request as one quoted positional argument
python -m agent.cli "Data Analyst, Bangalore"

# Show CLI usage
python -m agent.cli --help
```

When clarification is required, the CLI displays each question, accepts an
answer, and resumes the same graph thread. After the workflow finishes, it
prints the Markdown brief if one was produced. Otherwise, it reports whether
search was disabled, failed, or completed with zero postings.

The graph state also contains a JSON serialization at `json_output`; the CLI
does not currently print or save that JSON to a file.

## Zero-LLM Adzuna retrieval test

Before running the full agent, verify that the Adzuna data source works
independently of OpenAI. This command uses the existing Adzuna client directly,
makes one bounded title search (maximum 10 records), and prints normalized
posting evidence. It does not call OpenAI, LangChain, or LangGraph.

Configure `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in your local `.env`, then run:

```bash
python -m scripts.adzuna_smoke_test "Data Analyst" "Bangalore" in --limit 5
```

The command defaults to five postings and disables automatic HTTP retries to
avoid consuming additional API calls after a failed request. It reports the
retrieved sample, salary disclosure coverage, employers, posting dates, and
source URLs. A successful result validates Adzuna retrieval and normalization
only; it does not validate the LLM tool-calling path or the complete agent.

## Simulated sample scenarios

Run either complete workflow from the project root with the virtual
environment active:

```bash
python -m samples.run_data_analyst_bangalore
python -m samples.run_engineer_texas
```

Each command uses the real LangGraph workflow and analysis logic with
deterministic local fixtures; model and job-search service boundaries are
mocked, so no live LLM or Adzuna request or API credentials are required. The
Engineer/Texas scenario demonstrates clarification and same-thread resume.
Generated reports are saved as `samples/data_analyst_bangalore.md` and
`samples/engineer_texas.md`.
The Bangalore fixture includes explicitly fictional INR/annual salary
disclosures so the real compensation analysis produces comparable percentiles.

**All sample postings, employers, and computed results are fictional simulated
data, not live market results. Do not interpret these outputs as real vacancy,
demand, or compensation statistics.**

## Search and analysis behavior

- Search planning defaults to a target of 100 postings. The validated schema
  caps any target at 1,000.
- The default plan uses a 30-day posting-date window. Since the current Adzuna
  API path does not perform exact date filtering, the client applies date
  bounds locally.
- The graph allows at most two broadening retries. Broadening removes eligible
  planner-added terms or a planner-default lower date bound; it does not relax
  user-explicit constraints.
- Nonzero results are analyzed even when the target is not reached. The brief
  receives an incompleteness warning. Zero results do not trigger analysis.
- Postings are deduplicated by source job ID.
- When fewer than 10 unique postings are analyzed, the generated market summary includes a deterministic small-sample warning. The threshold is configurable in `agent/market_analysis.py`; observed findings remain in the summary as preliminary observations rather than being suppressed.
- Analysis runs in ordered batches of at most 200 postings.
- Salary distributions are separated by currency, pay period, and prediction
  status. Unknown or incomparable salary information is not filled in.
- A recommended salary band uses non-predicted values matching any requested
  currency and period. Without preferences, it selects the largest
  non-predicted group, with alphabetical currency/period tie-breaking. If no
  suitable group exists, no salary band is recommended.
- Skill prevalence is counted once per canonical skill per posting and uses
  only postings with nonempty descriptions as its denominator.
- The hiring-outlook policy selects `Hard to fill` only when the sample has at
  least 50 postings across at least 10 employers, at least 50 nonempty
  descriptions, and one extracted skill appearing in at least half of those
  descriptions. Otherwise it selects `Competitive` conservatively. The schema
  allows `Favourable`, but the current deterministic policy does not select
  it.

## Testing

The tests use dummy postings, mocked model responses, and mocked HTTP
responses; they do not require live LLM or Adzuna calls.

```bash
python -m pytest -v
```

Focused suites can be run individually, for example:

```bash
python -m pytest tests/test_cli.py -v
python -m pytest tests/test_graph.py tests/test_market_analysis_node.py -v
```

## Illustrative output structure

The following is a format outline only, not a real run or a statement of
market statistics:

```markdown
# Talent Market Brief

## Summary
<Evidence-based summary>

## Insights
- **<confidence>** (<posting count> postings): <finding>

## Recommendations
- **Suggested title:** <job title>
- **Salary band:** <comparable band, or unavailable>
- **Priority skills:** <skills found in the analyzed descriptions>

## Hiring outlook
<Favourable, Competitive, or Hard to fill, with a qualified evidence-based reason>

## Compensation evidence
<Disclosure coverage and comparable distributions, when available>

## Skills evidence
<Skill counts and prevalence for described postings>

## Run notes
<Questions, answers, assumptions, and limitations>
```

The actual Markdown renderer includes these sections and derives them from the
validated `MarketBrief`. The schema also supports a JSON representation of the
same brief in graph state.

## Current limitations and known constraints

- The graph uses `InMemorySaver`; interrupted state is not durable across
  process restarts.
- Adzuna live access is opt-in. One standalone Adzuna request succeeded, but
  the complete LangGraph workflow has not been validated end to end. The
  controlled end-to-end attempt stopped at the OpenAI model request because
  the API account had no remaining credits (`429 credit_balance_exhausted`);
  the Adzuna tool was not reached. Automated Adzuna HTTP tests use mock
  sessions.
- The Adzuna client does not apply a dedicated remote-work filter. It records
  this as a warning when a remote preference was requested.
- The client preserves salary currency and period only when a response states
  them explicitly. Neither of the two postings retained in the controlled live
  test had salary bounds, so that test could not demonstrate a comparable
  compensation distribution; it does not establish that all Adzuna postings
  lack salary information. The Bangalore offline sample uses explicitly
  fictional INR/annual metadata only to demonstrate the compensation
  calculations.
- Requested currency is not an Adzuna search filter.
- Adzuna does not provide exact posting-date filtering through this client;
  configured date bounds are applied locally, and postings without dates may
  be excluded when date filtering is active.
- Skill extraction uses a maintained phrase lexicon and can miss unlisted
  skills or phrasing variants.
- The hiring outlook is a conservative classification from posting evidence,
  not a measurement of candidate availability, application competition, or
  time-to-fill.
- The CLI currently prints Markdown only. It does not persist JSON, postings,
  or reports to files; the separate simulated sample commands write their
  demonstration reports under `samples/`.
- There is no dependency lockfile, packaged installer, or web UI.

## Assessment deliverables and future improvements

The current implementation includes the LangGraph workflow, validated
Pydantic schemas, a model-directed search tool, the Adzuna client, structured
market analysis, a runnable CLI, automated tests, and two reproducible
simulated sample executions. The one-page technical assessment write-up is
included in [WRITEUP.md](WRITEUP.md).

**Live-validation disclosure:** The complete live workflow has not been
verified. The controlled end-to-end attempt was blocked by exhausted OpenAI
API credits before the `search_jobs` tool could execute. The independent
Adzuna request did succeed, but it is not evidence that the full agent works
end to end. The sample reports are synthetic and are not substitutes for live
market evidence.

Possible follow-up work includes adding a dependency manifest and lockfile,
durable checkpoint storage, an authorized live integration verification
procedure for the complete workflow, expanded skill coverage, and optional
report export.
