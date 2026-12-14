"""Deterministic, lexicon-based skill extraction and prevalence analysis."""

import re
from collections import Counter
from collections.abc import Iterable

from analysis.metrics import deduplicate_postings
from schemas import NormalizedJobPosting, SkillPrevalence, SkillsAnalysis
from schemas.brief import _percentage_for_count

# Extend the canonical dictionary and aliases together; extraction is offline and
# intentionally limited to these maintained phrases.
SKILL_DICTIONARY: dict[str, tuple[str, ...]] = {
    "AWS": ("amazon web services", "aws"),
    "Azure": ("azure", "microsoft azure"),
    "C#": ("c#",),
    "C++": ("c++",),
    "Docker": ("docker",),
    "Excel": ("excel", "microsoft excel"),
    "Git": ("git",),
    "Google Cloud": ("gcp", "google cloud platform"),
    "Java": ("java",),
    "JavaScript": ("javascript", "js"),
    "Kubernetes": ("k8s", "kubernetes"),
    "Machine Learning": ("machine learning",),
    "Node.js": ("node.js", "nodejs"),
    "NumPy": ("numpy",),
    "Power BI": ("power bi",),
    "Python": ("python", "python 3"),
    "PostgreSQL": ("postgres", "postgresql", "postgre sql"),
    "React": ("react", "react.js"),
    "SQL": ("sql", "structured query language"),
    "Tableau": ("tableau",),
    "TypeScript": ("typescript",),
    "pandas": ("pandas",),
}
SKILL_ALIASES: dict[str, str] = {
    alias: canonical
    for canonical, aliases in SKILL_DICTIONARY.items()
    for alias in aliases
}
SKILL_EXTRACTION_LIMITATION = (
    "Skill extraction is lexicon-based and may miss skills not present in the "
    "maintained dictionary."
)


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    phrase_pattern = r"\s+".join(re.escape(part) for part in alias.split())
    sql_component_guard = r"(?<!postgre )" if alias.casefold() == "sql" else ""
    return re.compile(
        rf"(?<![A-Za-z0-9_.]){sql_component_guard}"
        rf"{phrase_pattern}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


_ALIAS_PATTERNS = tuple(
    (_compile_alias_pattern(alias), canonical)
    for alias, canonical in sorted(
        SKILL_ALIASES.items(),
        key=lambda item: (-len(item[0]), item[0]),
    )
)


def extract_skills(description: str | None) -> list[str]:
    """Extract canonical skills once each using bounded alias matching."""
    if not description or not description.strip():
        return []

    text = " ".join(description.split())
    found = {
        canonical
        for pattern, canonical in _ALIAS_PATTERNS
        if pattern.search(text)
    }
    return sorted(found, key=str.casefold)


def analyze_skills(
    postings: Iterable[NormalizedJobPosting],
) -> SkillsAnalysis:
    """Count canonical skills once per unique posting with a nonempty description."""
    unique_postings = deduplicate_postings(postings)
    described_postings = [
        posting
        for posting in unique_postings
        if posting.description and posting.description.strip()
    ]
    skill_counts: Counter[str] = Counter()
    for posting in described_postings:
        skill_counts.update(extract_skills(posting.description))

    ordered_skills = sorted(
        skill_counts.items(),
        key=lambda item: (-item[1], item[0].casefold()),
    )
    return SkillsAnalysis(
        description_posting_count=len(described_postings),
        skills=[
            SkillPrevalence(
                skill=skill,
                posting_count=count,
                prevalence_percent=_percentage_for_count(
                    count,
                    len(described_postings),
                ),
            )
            for skill, count in ordered_skills
        ],
        limitations=[SKILL_EXTRACTION_LIMITATION],
    )
