"""Standalone LangGraph node for evidence-based market analysis."""

import json
import re
from collections import Counter
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from agent.state import AgentState, DemandVolumeAnalysis
from analysis.metrics import (
    batch_postings,
    calculate_compensation_analysis,
    calculate_demand_metrics,
    deduplicate_postings,
    linear_percentile,
)
from analysis.skills import analyze_skills
from schemas import (
    SOURCE_ATTRIBUTION_UNAVAILABLE,
    MAX_POSTINGS_PER_ANALYSIS_BATCH,
    CompensationAnalysis,
    HiringOutlook,
    JobSearchCriteria,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    NormalizedJobPosting,
    RunNotes,
    SalaryBand,
    SalaryDistribution,
    SkillPrevalence,
    SkillsAnalysis,
)
from schemas.brief import _percentage_for_count
from utils.llm import get_chat_model

_OUTLOOK_LIMITATION = (
    "Job postings alone cannot establish candidate supply, application volume, "
    "or time-to-fill."
)
_NO_SALARY_LIMITATION = "No postings disclosed salary bounds."
_NO_DATES_LIMITATION = (
    "Posting dates were unavailable, so posting recency could not be assessed."
)
_HIGH_DEMAND_MIN_POSTINGS = 50
_HIGH_DEMAND_MIN_EMPLOYERS = 10
_HIGH_DEMAND_MIN_DESCRIPTIONS = 50
_HIGH_DEMAND_MIN_SKILL_PREVALENCE = Decimal("50.00")
MIN_POSTINGS_FOR_REPRESENTATIVE_MARKET_SUMMARY = 10


def _failure() -> AgentState:
    return {
        "workflow_status": "failed",
        "error": {
            "code": "market_analysis_failed",
            "message": "Market analysis could not be completed.",
            "retryable": False,
        },
    }


def _confidence_for_count(posting_count: int) -> str:
    if posting_count < 15:
        return "low"
    if posting_count < 50:
        return "medium"
    return "high"


def _small_sample_warning(posting_count: int) -> str | None:
    if posting_count >= MIN_POSTINGS_FOR_REPRESENTATIVE_MARKET_SUMMARY:
        return None

    posting_label = "posting" if posting_count == 1 else "postings"
    verb = "was" if posting_count == 1 else "were"
    return (
        f"Only {posting_count} unique job {posting_label} {verb} analysed, so "
        "the sample is too small to represent the wider hiring market; findings "
        "are preliminary observations, not market-wide conclusions."
    )


def _merge_count_maps(
    destination: Counter[str],
    source: Mapping[str, int],
) -> None:
    for key, count in source.items():
        destination[key] += count


def _calculate_batched_analysis(
    postings: list[NormalizedJobPosting],
) -> tuple[
    DemandVolumeAnalysis,
    CompensationAnalysis,
    SkillsAnalysis,
    dict[str, int],
]:
    title_counts: Counter[str] = Counter()
    location_counts: Counter[str] = Counter()
    employer_counts: Counter[str] = Counter()
    posting_date_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    description_posting_count = 0
    salary_disclosed_postings = 0
    salary_values: dict[tuple[str, str, bool | None], list[Decimal]] = {}
    salary_assumptions: dict[tuple[str, str, bool | None], set[str]] = {}
    batch_skills = []
    batch_list = batch_postings(postings)

    for batch in batch_list:
        demand = calculate_demand_metrics(batch)
        compensation = calculate_compensation_analysis(batch)
        skills = analyze_skills(batch)
        batch_skills.append(skills)

        _merge_count_maps(title_counts, demand["title_counts"])
        _merge_count_maps(location_counts, demand["location_counts"])
        salary_disclosed_postings += compensation.salary_disclosed_postings
        description_posting_count += skills.description_posting_count
        for skill in skills.skills:
            skill_counts[skill.skill] += skill.posting_count

        for posting in batch:
            employer_counts[posting.company] += 1
            if posting.posting_date is not None:
                posting_date_counts[posting.posting_date.isoformat()] += 1

            # A one-posting distribution exposes the same representative value
            # policy while retaining raw values for exact cross-batch percentiles.
            individual_compensation = calculate_compensation_analysis([posting])
            for distribution in individual_compensation.salary_distributions:
                key = (
                    distribution.currency,
                    distribution.period,
                    distribution.salary_is_predicted,
                )
                salary_values.setdefault(key, []).append(distribution.median)
                salary_assumptions.setdefault(key, set()).update(
                    distribution.assumptions
                )

    ordered_skill_names = sorted(
        skill_counts,
        key=lambda skill: (-skill_counts[skill], skill.casefold()),
    )
    skills_analysis = SkillsAnalysis(
        description_posting_count=description_posting_count,
        skills=[
            SkillPrevalence(
                skill=skill,
                posting_count=skill_counts[skill],
                prevalence_percent=_percentage_for_count(
                    skill_counts[skill],
                    description_posting_count,
                ),
            )
            for skill in ordered_skill_names
        ],
        limitations=list(
            dict.fromkeys(
                limitation
                for analysis in batch_skills
                for limitation in analysis.limitations
            )
        ),
    )

    distributions: list[SalaryDistribution] = []
    for (currency, period, is_predicted), values in sorted(
        salary_values.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
            -1 if item[0][2] is None else int(item[0][2]),
        ),
    ):
        assumptions = [
            assumption
            for assumption in (
                "Salary ranges with both bounds use their arithmetic midpoint.",
                "Salary records with one bound use that stated bound.",
            )
            if assumption in salary_assumptions[(currency, period, is_predicted)]
        ]
        distributions.append(
            SalaryDistribution(
                currency=currency,
                period=period,
                salary_is_predicted=is_predicted,
                sample_count=len(values),
                median=linear_percentile(values, 50),
                p25=linear_percentile(values, 25),
                p75=linear_percentile(values, 75),
                assumptions=assumptions,
            )
        )

    disclosed_postings = [
        posting
        for posting in postings
        if posting.salary_min is not None or posting.salary_max is not None
    ]
    incomparable_count = sum(
        posting.salary_currency is None or posting.salary_period is None
        for posting in disclosed_postings
    )
    invalid_value_count = sum(
        any(
            value is not None and not value.is_finite()
            for value in (posting.salary_min, posting.salary_max)
        )
        for posting in disclosed_postings
    )
    limitations: list[str] = []
    if incomparable_count:
        limitations.append(
            f"{incomparable_count} disclosed posting(s) lacked an explicit currency "
            "or salary period and were excluded from salary distributions."
        )
    if invalid_value_count:
        limitations.append(
            f"{invalid_value_count} disclosed posting(s) had non-finite salary values "
            "and were excluded from salary distributions."
        )
    if salary_disclosed_postings == 0:
        limitations.append(_NO_SALARY_LIMITATION)
    elif not distributions and not limitations:
        limitations.append(
            "Disclosed salary values could not be included in a comparable distribution."
        )

    compensation_analysis = CompensationAnalysis(
        total_postings=len(postings),
        salary_disclosed_postings=salary_disclosed_postings,
        disclosure_rate_percent=_percentage_for_count(
            salary_disclosed_postings,
            len(postings),
        ),
        salary_distributions=distributions,
        limitations=limitations,
    )
    demand_analysis: DemandVolumeAnalysis = {
        "posting_count": len(postings),
        "title_counts": dict(sorted(title_counts.items())),
        "location_counts": dict(sorted(location_counts.items())),
        "employer_counts": dict(sorted(employer_counts.items())),
        "posting_date_counts": dict(sorted(posting_date_counts.items())),
    }
    return (
        demand_analysis,
        compensation_analysis,
        skills_analysis,
        dict(posting_date_counts),
    )


def _make_insights(
    demand: DemandVolumeAnalysis,
    compensation: CompensationAnalysis,
    skills: SkillsAnalysis,
    posting_date_counts: Mapping[str, int],
) -> list[MarketInsight]:
    posting_count = demand["posting_count"]
    insights = [
        MarketInsight(
            finding=(
                f"The fetched sample contains {posting_count} unique job postings; "
                "this count is not an estimate of total market demand."
            ),
            confidence_level=_confidence_for_count(posting_count),
            supporting_posting_count=posting_count,
        )
    ]

    for title, count in sorted(
        demand["title_counts"].items(),
        key=lambda item: (-item[1], item[0].casefold()),
    )[:3]:
        insights.append(
            MarketInsight(
                finding=f'{count} fetched posting(s) use the title "{title}".',
                confidence_level=_confidence_for_count(count),
                supporting_posting_count=count,
            )
        )

    for location, count in sorted(
        demand["location_counts"].items(),
        key=lambda item: (-item[1], item[0].casefold()),
    )[:3]:
        insights.append(
            MarketInsight(
                finding=f"{count} fetched posting(s) list {location}.",
                confidence_level=_confidence_for_count(count),
                supporting_posting_count=count,
            )
        )

    for employer, count in sorted(
        demand["employer_counts"].items(),
        key=lambda item: (-item[1], item[0].casefold()),
    )[:3]:
        insights.append(
            MarketInsight(
                finding=f"{employer} appears in {count} fetched posting(s).",
                confidence_level=_confidence_for_count(count),
                supporting_posting_count=count,
            )
        )

    dated_count = sum(posting_date_counts.values())
    if dated_count:
        latest_date = max(posting_date_counts)
        insights.append(
            MarketInsight(
                finding=(
                    f"The latest available posting date is {latest_date}; "
                    f"dates are available for {dated_count} of {posting_count} postings."
                ),
                confidence_level=_confidence_for_count(dated_count),
                supporting_posting_count=dated_count,
            )
        )

    if compensation.salary_disclosed_postings:
        insights.append(
            MarketInsight(
                finding=(
                    f"{compensation.salary_disclosed_postings} of {posting_count} "
                    f"postings disclose salary ({compensation.disclosure_rate_percent}%)."
                ),
                confidence_level=_confidence_for_count(
                    compensation.salary_disclosed_postings
                ),
                supporting_posting_count=compensation.salary_disclosed_postings,
            )
        )

    for distribution in compensation.salary_distributions:
        predicted_label = (
            "predicted"
            if distribution.salary_is_predicted is True
            else "not marked predicted"
            if distribution.salary_is_predicted is False
            else "unknown prediction status"
        )
        insights.append(
            MarketInsight(
                finding=(
                    f"For {distribution.sample_count} {predicted_label} posting(s) "
                    f"with explicit {distribution.currency} {distribution.period} pay, "
                    f"median is {distribution.median}, with p25-p75 "
                    f"{distribution.p25}-{distribution.p75}."
                ),
                confidence_level=_confidence_for_count(distribution.sample_count),
                supporting_posting_count=distribution.sample_count,
            )
        )

    for skill in skills.skills[:5]:
        insights.append(
            MarketInsight(
                finding=(
                    f"{skill.skill} appears in {skill.posting_count} of "
                    f"{skills.description_posting_count} described posting(s) "
                    f"({skill.prevalence_percent}%)."
                ),
                confidence_level=_confidence_for_count(skill.posting_count),
                supporting_posting_count=skill.posting_count,
            )
        )
    return insights


def _criteria_from_state(state: AgentState) -> JobSearchCriteria | None:
    raw_criteria = state.get("validated_criteria")
    if isinstance(raw_criteria, JobSearchCriteria):
        return JobSearchCriteria.model_validate(
            raw_criteria.model_dump(mode="python")
        )
    if isinstance(raw_criteria, dict):
        return JobSearchCriteria.model_validate(raw_criteria)
    if raw_criteria is not None:
        raise TypeError("validated criteria have an invalid type")
    return None


def _recommended_title(
    criteria: JobSearchCriteria | None,
    demand: DemandVolumeAnalysis,
) -> str:
    if criteria is not None:
        return criteria.role
    title_counts = demand["title_counts"]
    return sorted(
        title_counts,
        key=lambda title: (-title_counts[title], title.casefold()),
    )[0]


def _recommended_salary_band(
    compensation: CompensationAnalysis,
    criteria: JobSearchCriteria | None,
) -> tuple[SalaryBand | None, str, bool]:
    requested_currency = criteria.currency if criteria is not None else None
    requested_period = criteria.salary_period if criteria is not None else None
    candidates = [
        distribution
        for distribution in compensation.salary_distributions
        if distribution.salary_is_predicted is False
    ]
    if requested_currency is not None:
        candidates = [
            distribution
            for distribution in candidates
            if distribution.currency == requested_currency
        ]
    if requested_period is not None:
        candidates = [
            distribution
            for distribution in candidates
            if distribution.period == requested_period
        ]

    if not candidates:
        preferences = []
        if requested_currency is not None:
            preferences.append(f"currency {requested_currency}")
        if requested_period is not None:
            preferences.append(f"period {requested_period}")
        if preferences:
            preference_text = " and ".join(preferences)
            note = (
                "No non-predicted salary distribution matched the requested "
                f"{preference_text}; no other currency or period was substituted."
            )
        else:
            note = (
                "No comparable non-predicted salary distribution was available; "
                "no salary band was recommended."
            )
        return None, note, True

    distribution = min(
        candidates,
        key=lambda item: (
            -item.sample_count,
            item.currency,
            item.period,
        ),
    )
    selection_policy = (
        "selected the largest matching non-predicted distribution, breaking ties "
        "by currency and then period alphabetically"
    )
    if requested_currency is None and requested_period is None:
        note = (
            "With no requested currency or period, the salary recommendation "
            f"{selection_policy}."
        )
    else:
        requested = []
        if requested_currency is not None:
            requested.append(f"currency {requested_currency}")
        if requested_period is not None:
            requested.append(f"period {requested_period}")
        note = (
            f"The salary recommendation matches the requested {' and '.join(requested)}; "
            f"among matching groups it {selection_policy}."
        )
    return (
        SalaryBand(
            minimum=distribution.p25,
            maximum=distribution.p75,
            currency=distribution.currency,
            period=distribution.period,
        ),
        note,
        False,
    )


def _select_hiring_outlook(
    demand: DemandVolumeAnalysis,
    compensation: CompensationAnalysis,
    skills: SkillsAnalysis,
) -> HiringOutlook:
    posting_count = demand["posting_count"]
    employer_count = len(demand["employer_counts"])
    shared_skills = [
        skill
        for skill in skills.skills
        if skill.prevalence_percent >= _HIGH_DEMAND_MIN_SKILL_PREVALENCE
    ]
    high_demand_signal = (
        posting_count >= _HIGH_DEMAND_MIN_POSTINGS
        and employer_count >= _HIGH_DEMAND_MIN_EMPLOYERS
        and skills.description_posting_count >= _HIGH_DEMAND_MIN_DESCRIPTIONS
        and bool(shared_skills)
    )
    salary_evidence = (
        f"Salary was disclosed in {compensation.salary_disclosed_postings} of "
        f"{compensation.total_postings} postings."
    )
    if high_demand_signal:
        skill = shared_skills[0]
        reason = (
            f"The fetched sample contains {posting_count} postings across "
            f"{employer_count} employers, with {skill.skill} in {skill.posting_count} "
            f"of {skills.description_posting_count} descriptions. This meets the "
            "policy's high observed-demand signal for Hard to fill, but does not "
            "establish candidate scarcity, candidate supply, application volume, "
            f"or time-to-fill. {salary_evidence}"
        )
        return HiringOutlook(outlook="Hard to fill", reason=reason)

    evidence_gaps = []
    if posting_count < _HIGH_DEMAND_MIN_POSTINGS:
        evidence_gaps.append(
            f"the sample has fewer than {_HIGH_DEMAND_MIN_POSTINGS} postings"
        )
    if employer_count < _HIGH_DEMAND_MIN_EMPLOYERS:
        evidence_gaps.append(
            f"the postings cover fewer than {_HIGH_DEMAND_MIN_EMPLOYERS} employers"
        )
    if skills.description_posting_count < _HIGH_DEMAND_MIN_DESCRIPTIONS:
        evidence_gaps.append(
            "fewer than 50 postings have usable descriptions"
        )
    if not shared_skills:
        evidence_gaps.append(
            "no skill appears in at least half of the described postings"
        )
    gap_text = "; ".join(evidence_gaps)
    reason = (
        f"The fetched sample contains {posting_count} postings across "
        f"{employer_count} employers, but {gap_text}. Competitive is the conservative "
        "classification because the evidence does not support a reliable distinction "
        "between the outlook categories; it is not a finding of candidate competition. "
        f"{_OUTLOOK_LIMITATION} Favourable is not supported without candidate-supply "
        f"evidence or an external pay benchmark. {salary_evidence}"
    )
    return HiringOutlook(outlook="Competitive", reason=reason)


def _validate_llm_output(value: Any) -> MarketBrief:
    if isinstance(value, MarketBrief):
        value = value.model_dump(mode="python")
    brief = MarketBrief.model_validate(value)
    sentences = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", brief.summary.strip())
        if sentence.strip()
    ]
    if not 2 <= len(sentences) <= 3:
        raise ValueError("market brief summary must contain two or three sentences")
    return brief


def _interpret_with_llm(
    state: AgentState,
    demand: DemandVolumeAnalysis,
    compensation: CompensationAnalysis,
    skills: SkillsAnalysis,
) -> MarketBrief:
    criteria = _criteria_from_state(state)
    evidence = {
        "original_user_request": state.get("original_user_request", ""),
        "requested_salary_currency": (
            criteria.currency if criteria is not None else None
        ),
        "requested_salary_period": (
            criteria.salary_period if criteria is not None else None
        ),
        "demand_analysis": demand,
        "compensation_analysis": compensation.model_dump(mode="json"),
        "skills_analysis": skills.model_dump(mode="json"),
        "search_warnings": state.get("search_warnings", []),
        "source_attribution": state.get(
            "source_attribution",
            SOURCE_ATTRIBUTION_UNAVAILABLE,
        ),
        "collection_date": (
            state["collection_date"].isoformat()
            if state.get("collection_date") is not None
            else None
        ),
    }
    structured_model = get_chat_model().with_structured_output(MarketBrief)
    result = structured_model.invoke(
        [
            SystemMessage(
                content=(
                    "Write a concise market interpretation using only the supplied "
                    "posting evidence. Return the required structured MarketBrief. "
                    "Make the summary 2-3 sentences. Do not invent counts, salary "
                    "values, dates, skills, employers, or market-wide conclusions. "
                    "Do not infer candidate supply, applicant volume, or time-to-fill "
                    "from job postings. If evidence is limited, qualify the conclusion. "
                    "Use the supplied evidence for recommendations."
                )
            ),
            HumanMessage(content=json.dumps(evidence, default=str)),
        ]
    )
    return _validate_llm_output(result)


def _run_notes(
    state: AgentState,
    postings: list[NormalizedJobPosting],
    compensation: CompensationAnalysis,
    skills: SkillsAnalysis,
    posting_date_counts: Mapping[str, int],
    salary_selection_note: str,
    salary_selection_is_limitation: bool,
) -> RunNotes:
    assumptions = [
        "Posting counts describe the fetched unique sample, not total market demand.",
        (
            "Salary distributions use only explicit currency and salary period and "
            "keep predicted, non-predicted, and unknown prediction statuses separate."
        ),
        (
            "Hard to fill requires at least 50 postings across 10 employers, at least "
            "50 described postings, and one skill in at least half of descriptions; "
            "otherwise Competitive is the conservative classification."
        ),
    ]
    if not salary_selection_is_limitation:
        assumptions.append(salary_selection_note)
    assumptions.extend(
        assumption
        for distribution in compensation.salary_distributions
        for assumption in distribution.assumptions
    )
    if compensation.salary_distributions and not any(
        distribution.salary_is_predicted is False
        for distribution in compensation.salary_distributions
    ):
        assumptions.append(
            "No non-predicted salary distribution was available for the recommendation."
        )

    limitations = list(state.get("search_warnings", []))
    limitations.extend(compensation.limitations)
    limitations.extend(skills.limitations)
    if salary_selection_is_limitation:
        limitations.append(salary_selection_note)
    if not posting_date_counts:
        limitations.append(_NO_DATES_LIMITATION)

    questions = state.get("clarification_questions", [])
    answers = state.get("clarification_answers", [])
    if not isinstance(questions, list) or not all(
        isinstance(question, str) for question in questions
    ):
        raise ValueError("clarification questions are malformed")
    if not isinstance(answers, list) or not all(
        isinstance(answer, str) for answer in answers
    ):
        raise ValueError("clarification answers are malformed")

    return RunNotes(
        questions_asked=questions,
        answers_received=answers,
        postings_analysed=len(postings),
        assumptions=list(dict.fromkeys(assumptions)),
        limitations=list(dict.fromkeys(limitations)),
    )


def _render_markdown(brief: MarketBrief) -> str:
    lines = [
        "# Talent Market Brief",
        "",
        "## Data source",
        f"- Source attribution: {brief.source_attribution}",
        "- Collection date: "
        + (
            brief.collection_date.isoformat()
            if brief.collection_date is not None
            else "Not applicable (simulated data or unavailable)."
        ),
        "",
        "## Summary",
        brief.summary,
        "",
        "## Insights",
    ]
    lines.extend(
        f"- **{insight.confidence_level.title()}** "
        f"({insight.supporting_posting_count} postings): {insight.finding}"
        for insight in brief.insights
    )
    lines.extend(["", "## Recommendations"])
    for recommendation in brief.recommendations:
        lines.append(f"- **Suggested title:** {recommendation.suggested_job_title}")
        if recommendation.salary_band is None:
            lines.append("- **Salary band:** unavailable from comparable non-predicted data")
        else:
            band = recommendation.salary_band
            lines.append(
                "- **Salary band:** "
                f"{band.minimum}-{band.maximum} {band.currency or ''} "
                f"{band.period or ''}".strip()
            )
        lines.append(
            "- **Priority skills:** "
            + (", ".join(recommendation.priority_skills) or "No skills identified")
        )
    lines.extend(
        [
            "",
            "## Hiring outlook",
            f"**{brief.hiring_outlook.outlook}:** {brief.hiring_outlook.reason}",
            "",
            "## Compensation evidence",
        ]
    )
    if brief.compensation_analysis is not None:
        comp = brief.compensation_analysis
        lines.append(
            f"- Salary disclosed: {comp.salary_disclosed_postings}/"
            f"{comp.total_postings} postings ({comp.disclosure_rate_percent}%)."
        )
        for distribution in comp.salary_distributions:
            predicted = (
                "predicted"
                if distribution.salary_is_predicted is True
                else "not marked predicted"
                if distribution.salary_is_predicted is False
                else "prediction status unknown"
            )
            lines.append(
                f"- {distribution.currency} {distribution.period} ({predicted}, "
                f"n={distribution.sample_count}): median {distribution.median}; "
                f"p25-p75 {distribution.p25}-{distribution.p75}."
            )
        lines.extend(f"- Limitation: {item}" for item in comp.limitations)
    lines.extend(["", "## Skills evidence"])
    if brief.skills_analysis is not None:
        skill_analysis = brief.skills_analysis
        lines.append(
            f"Skills were measured across {skill_analysis.description_posting_count} "
            "postings with nonempty descriptions."
        )
        lines.extend(
            f"- {skill.skill}: {skill.posting_count} postings "
            f"({skill.prevalence_percent}%)."
            for skill in skill_analysis.skills
        )
        lines.extend(f"- Limitation: {item}" for item in skill_analysis.limitations)
    lines.extend(["", "## Run notes"])
    notes = brief.run_notes
    lines.append(f"- Postings analysed: {notes.postings_analysed}")
    lines.append(
        "- Questions asked: "
        + (", ".join(notes.questions_asked) or "None")
    )
    lines.append(
        "- Answers received: "
        + (", ".join(notes.answers_received) or "None")
    )
    lines.extend(f"- Assumption: {item}" for item in notes.assumptions)
    lines.extend(f"- Limitation: {item}" for item in notes.limitations)
    return "\n".join(lines)


def market_analysis_node(state: AgentState) -> AgentState:
    """Analyse completed sufficient search results without changing search state."""
    if (
        state.get("search_status") != "completed"
        or state.get("data_status") != "sufficient"
    ):
        return {}

    try:
        processing_state: AgentState = dict(state)
        processing_state["workflow_status"] = "analyzing"
        raw_postings = state.get("postings", [])
        if not isinstance(raw_postings, list):
            raise TypeError("postings must be a list")
        postings = deduplicate_postings(
            [NormalizedJobPosting.model_validate(posting) for posting in raw_postings]
        )
        if not postings:
            return {}

        (
            demand_analysis,
            compensation_analysis,
            skills_analysis,
            posting_date_counts,
        ) = _calculate_batched_analysis(postings)
        criteria = _criteria_from_state(processing_state)
        generated_brief = _interpret_with_llm(
            processing_state,
            demand_analysis,
            compensation_analysis,
            skills_analysis,
        )
        salary_band, salary_selection_note, salary_selection_is_limitation = (
            _recommended_salary_band(compensation_analysis, criteria)
        )
        notes = _run_notes(
            processing_state,
            postings,
            compensation_analysis,
            skills_analysis,
            posting_date_counts,
            salary_selection_note,
            salary_selection_is_limitation,
        )
        llm_title = (
            generated_brief.recommendations[0].suggested_job_title
            if generated_brief.recommendations
            else _recommended_title(criteria, demand_analysis)
        )
        recommendations = [
            MarketRecommendations(
                suggested_job_title=llm_title,
                salary_band=salary_band,
                priority_skills=[
                    skill.skill for skill in skills_analysis.skills[:5]
                ],
            )
        ]
        summary = generated_brief.summary
        small_sample_warning = _small_sample_warning(len(postings))
        if small_sample_warning is not None:
            summary = f"{summary.rstrip().rstrip('.!?')}; {small_sample_warning}"
        brief = MarketBrief(
            summary=summary,
            insights=_make_insights(
                demand_analysis,
                compensation_analysis,
                skills_analysis,
                posting_date_counts,
            ),
            recommendations=recommendations,
            hiring_outlook=_select_hiring_outlook(
                demand_analysis,
                compensation_analysis,
                skills_analysis,
            ),
            compensation_analysis=compensation_analysis,
            skills_analysis=skills_analysis,
            source_attribution=state.get(
                "source_attribution",
                SOURCE_ATTRIBUTION_UNAVAILABLE,
            ),
            collection_date=state.get("collection_date"),
            run_notes=notes,
        )
        batch_count = len(batch_postings(postings))
        update: AgentState = {
            "demand_analysis": demand_analysis,
            "compensation_analysis": compensation_analysis,
            "skills_analysis": skills_analysis,
            "analysis_batch": {
                "total_postings": len(postings),
                "batch_size": MAX_POSTINGS_PER_ANALYSIS_BATCH,
                "total_batches": batch_count,
                "completed_batches": list(range(batch_count)),
                "current_batch": None,
            },
            "market_brief": brief,
            "json_output": brief.model_dump_json(indent=2),
            "markdown_output": _render_markdown(brief),
            "run_notes": notes,
            "assumptions": notes.assumptions,
            "workflow_status": "completed",
        }
        return update
    except Exception:
        return _failure()
