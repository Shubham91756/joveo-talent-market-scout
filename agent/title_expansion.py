"""LLM-assisted, structured expansion of job titles."""

from langchain_core.messages import HumanMessage, SystemMessage

from schemas import TitleExpansion
from utils.llm import get_chat_model

TITLE_EXPANSION_WARNING = (
    "Title expansion was unavailable or invalid; using the requested role only."
)
_TITLE_EXPANSION_PROMPT = (
    "Suggest at most five genuine, close occupational equivalents for the requested "
    "job role. Return no unrelated roles, no seniority changes, and no broad adjacent "
    "job families. Do not add a title merely because it shares an industry, skill, "
    "or employer. If no close equivalents exist, return an empty list. Do not repeat "
    "the requested role in suggested_titles."
)


def _deduplicate_titles(titles: list[str]) -> list[str]:
    deduplicated: list[str] = []
    seen: set[str] = set()
    for title in titles:
        normalized = " ".join(title.split()).casefold()
        if normalized not in seen:
            deduplicated.append(title)
            seen.add(normalized)
    return deduplicated


def expand_job_titles(role: str) -> tuple[list[str], str | None]:
    """Return the original role plus validated close equivalents, or a safe fallback."""
    try:
        structured_model = get_chat_model().with_structured_output(TitleExpansion)
        response = structured_model.invoke(
            [
                SystemMessage(content=_TITLE_EXPANSION_PROMPT),
                HumanMessage(content=f"Requested job role: {role}"),
            ]
        )
        expansion = TitleExpansion.model_validate(response)
    except Exception:
        return [role], TITLE_EXPANSION_WARNING

    return _deduplicate_titles([role, *expansion.suggested_titles]), None
