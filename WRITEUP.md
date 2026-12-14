# Joveo Talent Market Scout Agent

## Technical Approach and Design Decisions

### Architecture

I built the agent in Python with LangGraph, LangChain, and Pydantic. Rather than placing the workflow in one sequential script, I used a `StateGraph` with separate nodes for intake, clarification, criteria resolution, search planning, job search, search broadening, finalization, and market analysis. Conditional edges route requests according to whether clarification is needed, search succeeded, results are available, or another approved attempt is possible. A typed `AgentState` carries validated criteria, the search plan, postings, warnings, analysis results, and output between nodes.

The `search_jobs` capability is exposed as a LangChain tool and bound to the search model. The model issues a tool call, but the application validates its name, identifier, arguments, Pydantic schema, and equivalence to the approved `SearchPlan` before execution. Search-plan provenance prevents broadening user-specified constraints. The workflow permits no more than two broadening retries, deduplicates postings by job ID, and retains successful partial results if a later attempt fails.

Pydantic models define criteria, normalized postings, plans, and the structured market brief. Analysis produces demand, compensation, and skill results; the final brief is available as JSON and readable Markdown. Salary distributions require explicit salary value(s), currency, and pay period, so missing or incomparable salary information is not inferred.

### Human-in-the-loop

The agent does not interrupt clear requests unnecessarily. When role or location details need clarification, the clarification node uses LangGraph’s `interrupt()` mechanism to ask targeted questions. For example, “Engineer, Texas” asks for an engineering specialty and whether the search should cover the state or a particular city. The CLI accepts answers and resumes with `Command(resume=...)` on the same thread. An in-memory checkpointer supports that resume during the process lifetime; it does not persist interrupted runs across restarts.

### Failure Modes and Limitations

The sample runs use deterministic, explicitly fictional postings and mocked model and job-search responses. They demonstrate graph execution and analysis only; sample statistics must not be interpreted as actual labor-market results. A separate controlled Adzuna API request returned HTTP 200 with five raw records; two unique postings passed the local 30-day filter, and neither retained posting contained salary bounds. This was an isolated API test, not a complete agent run.

A controlled end-to-end agent attempt was then blocked at the first OpenAI model request by HTTP 429, error code `credit_balance_exhausted`. The search tool was not invoked during that attempt. Consequently, the complete live workflow remains unverified. The failure establishes an API-credit limitation during validation; it does not establish that the model/tool integration is defective. Small posting samples can produce unstable estimates, so findings are tied to the observed sample. Skill prevalence relies on a maintained phrase lexicon and can miss unlisted skills or misinterpret context. Hiring outlook is a conservative classification from posting evidence: the current deterministic policy does not select “Favourable” and cannot establish candidate supply, competition, or time-to-hire. Comparable compensation analysis also depends on explicit salary bounds, currency, and period.

### Future Improvements

I would next restore access to a funded LLM API account and validate the complete end-to-end workflow with authorized live Adzuna credentials. I would then expand retrieval testing across different roles and locations and assess posting quality without treating simulated results as evidence.

I would also consider durable checkpoint storage, a lightweight interface for clarification, and an optional human approval step for reviewing search plans. These additions should preserve the current constraints: user-provided criteria remain explicit, search broadening remains bounded, and conclusions remain traceable to collected postings.

## Closing

The main design priority is a traceable, bounded workflow: requests are clarified when needed, tool calls are validated, retries respect provenance, and conclusions describe the retrieved sample. The current implementation provides an offline demonstration; live-data validation and stronger market-level inference remain open work.
