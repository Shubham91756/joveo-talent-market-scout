"""Intake and deterministic request-clarity assessment."""

import re

from agent.state import MAX_CLARIFICATION_QUESTIONS, AgentState
from schemas import ConstraintOrigin, JobSearchCriteria, JobSearchCriteriaProvenance

_LOCATION_MARKER = re.compile(r"\b(?:in|near|around|within|at)\b", re.IGNORECASE)
_VAGUE_LOCATION_SUFFIX = re.compile(
    r"\b(?:anywhere|somewhere|wherever|any location|any city|near me)\s*[.!?]*$",
    re.IGNORECASE,
)
_LEADING_REQUEST = re.compile(
    r"^(?:please\s+)?(?:"
    r"i(?:['’]m| am)\s+(?:looking|searching)\s+for|"
    r"i\s+(?:want|need)(?:\s+to)?(?:\s+find)?|"
    r"find|search(?:\s+for)?|look(?:ing)?\s+for|show(?:\s+me)?|hire"
    r")\s+",
    re.IGNORECASE,
)
_TRAILING_JOB_WORDS = re.compile(
    r"\s+(?:jobs?|roles?|positions?|openings?|opportunities)\s*$",
    re.IGNORECASE,
)
_AMBIGUOUS_ROLE_PREFIX = re.compile(
    r"^(?:(?:me|jobs?|roles?|positions?)\s+(?:for|as)\b|me\b)",
    re.IGNORECASE,
)
_LEADING_WORK_PREFERENCE = re.compile(
    r"^(?P<preference>remote|hybrid|onsite|on-site)\b(?:\s+|$)",
    re.IGNORECASE,
)
_TRAILING_WORK_PREFERENCE = re.compile(
    r"(?:[,;]\s*|\s+)(?:preferably\s+)?"
    r"(?P<preference>remote|hybrid|onsite|on-site)\s*[.!?]*$",
    re.IGNORECASE,
)
_ENGINEERING_ROLE = re.compile(r"^(?:engineer|engineering)$", re.IGNORECASE)
_ENGINEERING_SPECIALTY_QUESTION = (
    "Which engineering specialty do you mean (for example, software, mechanical, "
    "electrical, or another engineering discipline)?"
)
_CURRENCY_ALIASES = {
    "us dollars": "USD",
    "u.s. dollars": "USD",
    "canadian dollars": "CAD",
    "australian dollars": "AUD",
    "new zealand dollars": "NZD",
    "indian rupees": "INR",
    "british pounds": "GBP",
    "pounds sterling": "GBP",
    "euros": "EUR",
    "yen": "JPY",
    "swiss francs": "CHF",
}
_CURRENCY_CODES = (
    "USD", "CAD", "AUD", "NZD", "INR", "GBP", "EUR", "JPY", "CHF", "SGD",
    "ZAR", "BRL", "CNY", "MXN", "KRW", "AED",
)
_CURRENCY_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(
        re.escape(value)
        for value in sorted(
            (*_CURRENCY_ALIASES, *_CURRENCY_CODES),
            key=len,
            reverse=True,
        )
    )
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)
_SENIORITY_PATTERN = re.compile(
    r"\b(?P<value>entry[- ]level|junior|mid[- ]level|mid|senior|staff|principal|lead)\b",
    re.IGNORECASE,
)
_EMPLOYMENT_TYPE_PATTERN = re.compile(
    r"\b(?P<value>full[- ]time|part[- ]time|contract(?:or)?|permanent|internship)\b",
    re.IGNORECASE,
)
_SALARY_PERIOD_PATTERN = re.compile(
    r"\b(?P<value>per\s+hour|per\s+month|per\s+year|hourly|monthly|annual|annually|yearly)\b",
    re.IGNORECASE,
)
_SEARCH_TERMS_PATTERN = re.compile(
    r"\b(?:search terms?|keywords?)\s*:\s*(?P<terms>[^.;]+)",
    re.IGNORECASE,
)
_COUNTRY_CODES = {
    "united states of america": "us",
    "united arab emirates": "ae",
    "united kingdom": "gb",
    "great britain": "gb",
    "south korea": "kr",
    "south africa": "za",
    "new zealand": "nz",
    "united states": "us",
    "usa": "us",
    "u.s.": "us",
    "us": "us",
    "uk": "gb",
    "england": "gb",
    "canada": "ca",
    "india": "in",
    "australia": "au",
    "ireland": "ie",
    "singapore": "sg",
    "germany": "de",
    "france": "fr",
    "spain": "es",
    "italy": "it",
    "netherlands": "nl",
    "brazil": "br",
    "japan": "jp",
    "china": "cn",
    "mexico": "mx",
}
_VAGUE_ROLES = {
    "anything",
    "career",
    "careers",
    "employment",
    "job",
    "jobs",
    "opportunities",
    "position",
    "positions",
    "role",
    "roles",
    "something",
    "work",
}
_VAGUE_LOCATIONS = {
    "any city",
    "any location",
    "anywhere",
    "me",
    "near me",
    "somewhere",
    "wherever",
}
_KNOWN_LOCATION_COUNTRY_CODES = {
    "bangalore": "in",
    "bengaluru": "in",
}
_US_STATES = frozenset(
    {
        "alabama",
        "alaska",
        "arizona",
        "arkansas",
        "california",
        "colorado",
        "connecticut",
        "delaware",
        "florida",
        "georgia",
        "hawaii",
        "idaho",
        "illinois",
        "indiana",
        "iowa",
        "kansas",
        "kentucky",
        "louisiana",
        "maine",
        "maryland",
        "massachusetts",
        "michigan",
        "minnesota",
        "mississippi",
        "missouri",
        "montana",
        "nebraska",
        "nevada",
        "new hampshire",
        "new jersey",
        "new mexico",
        "new york",
        "north carolina",
        "north dakota",
        "ohio",
        "oklahoma",
        "oregon",
        "pennsylvania",
        "rhode island",
        "south carolina",
        "south dakota",
        "tennessee",
        "texas",
        "utah",
        "vermont",
        "virginia",
        "washington",
        "west virginia",
        "wisconsin",
        "wyoming",
    }
)


def _clean_phrase(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \t\r\n,.;:!?\"'")


def _is_vague(value: str | None, vague_values: set[str]) -> bool:
    return value is None or value.casefold() in vague_values


def _extract_optional_criteria(request: str) -> tuple[str, dict[str, object]]:
    """Extract explicitly stated optional criteria and remove them from role text."""
    cleaned_request = request
    optional: dict[str, object] = {}

    terms_match = _SEARCH_TERMS_PATTERN.search(cleaned_request)
    if terms_match is not None:
        terms = [
            _clean_phrase(term)
            for term in re.split(r",|\band\b", terms_match.group("terms"), flags=re.I)
        ]
        optional["search_terms"] = [term for term in terms if term]
        cleaned_request = _SEARCH_TERMS_PATTERN.sub(" ", cleaned_request, count=1)

    seniority_match = _SENIORITY_PATTERN.search(cleaned_request)
    if seniority_match is not None:
        seniority = " ".join(seniority_match.group("value").casefold().split())
        optional["seniority"] = {
            "entry level": "entry-level",
            "mid": "mid-level",
            "mid level": "mid-level",
        }.get(seniority, seniority)
        cleaned_request = _SENIORITY_PATTERN.sub(" ", cleaned_request, count=1)

    employment_match = _EMPLOYMENT_TYPE_PATTERN.search(cleaned_request)
    if employment_match is not None:
        employment_type = " ".join(
            employment_match.group("value").casefold().split()
        ).replace(" ", "-")
        optional["employment_type"] = {
            "contractor": "contract",
        }.get(employment_type, employment_type)
        cleaned_request = _EMPLOYMENT_TYPE_PATTERN.sub(
            " ", cleaned_request, count=1
        )

    period_match = _SALARY_PERIOD_PATTERN.search(cleaned_request)
    if period_match is not None:
        period = " ".join(period_match.group("value").casefold().split())
        optional["salary_period"] = {
            "per hour": "hourly",
            "per month": "monthly",
            "per year": "annual",
            "annually": "annual",
            "yearly": "annual",
        }.get(period, period)
        cleaned_request = _SALARY_PERIOD_PATTERN.sub(" ", cleaned_request, count=1)

    currency_match = _CURRENCY_PATTERN.search(cleaned_request)
    if currency_match is not None:
        currency = currency_match.group(0).casefold()
        optional["currency"] = _CURRENCY_ALIASES.get(
            currency,
            currency.upper(),
        )
        cleaned_request = _CURRENCY_PATTERN.sub(" ", cleaned_request, count=1)

    cleaned_request = re.sub(
        r"\b(?:salary|compensation|pay|currency|period)\b\s*(?:in|of|:|=)?",
        " ",
        cleaned_request,
        flags=re.IGNORECASE,
    )
    cleaned_request = re.sub(r",\s*(?:,\s*)+", ", ", cleaned_request)
    cleaned_request = re.sub(r"(?:,\s*)+$", "", cleaned_request).strip()
    return cleaned_request, optional


def _comma_separated_parts(request_body: str) -> tuple[str, str] | None:
    if any(separator in request_body for separator in ("—", "–", "-")):
        return None
    parts = [_clean_phrase(part) for part in request_body.split(",")]
    parts = [part for part in parts if part]
    if len(parts) < 2:
        return None
    if len(parts) == 2:
        return parts[0], parts[1]
    if _country_code_for(parts[-1]) is not None:
        return parts[0], ", ".join(parts[1:])
    return ", ".join(parts[:-1]), parts[-1]


def _has_explicit_request_shape(request: str) -> bool:
    has_location_marker = bool(_LOCATION_MARKER.search(request))
    if has_location_marker:
        return (
            _LEADING_REQUEST.match(request) is not None
            and len(list(_LOCATION_MARKER.finditer(request))) == 1
        )

    request_body = _LEADING_REQUEST.sub("", request.strip())
    request_body = _TRAILING_WORK_PREFERENCE.sub("", request_body).rstrip(" ,;")
    return _comma_separated_parts(request_body) is not None


def _extract_request_parts(
    request: str,
) -> tuple[str | None, str | None, str | None, bool]:
    request_body = _LEADING_REQUEST.sub("", request.strip())
    trailing_preference_match = _TRAILING_WORK_PREFERENCE.search(request_body)
    trailing_preference = None
    if trailing_preference_match is not None:
        trailing_preference = trailing_preference_match.group("preference").casefold()
        if trailing_preference == "on-site":
            trailing_preference = "onsite"
        request_body = request_body[: trailing_preference_match.start()].rstrip(" ,;")

    location_match = _LOCATION_MARKER.search(request_body)
    if location_match is not None:
        role_text = request_body[: location_match.start()]
        location_text = request_body[location_match.end() :]
    else:
        comma_parts = _comma_separated_parts(request_body)
        if comma_parts is not None:
            role_text, location_text = comma_parts
        else:
            vague_location_match = _VAGUE_LOCATION_SUFFIX.search(request_body)
            if vague_location_match is None:
                role_text = request_body
                location_text = ""
            else:
                role_text = request_body[: vague_location_match.start()]
                location_text = vague_location_match.group()

    role = _clean_phrase(role_text)
    leading_preference_match = _LEADING_WORK_PREFERENCE.match(role)
    leading_preference = None
    if leading_preference_match is not None:
        leading_preference = leading_preference_match.group("preference").casefold()
        if leading_preference == "on-site":
            leading_preference = "onsite"
        role = role[leading_preference_match.end() :]

    role = re.sub(r"^(?:a|an|the)\s+", "", role, flags=re.IGNORECASE)
    role = re.sub(
        r"^(?:job|position|role|work)\s+as\s+",
        "",
        role,
        flags=re.IGNORECASE,
    )
    role = _TRAILING_JOB_WORDS.sub("", role)
    role = _clean_phrase(role)

    location = _clean_phrase(location_text)
    if trailing_preference is None:
        trailing_preference_match = _TRAILING_WORK_PREFERENCE.search(location)
        if trailing_preference_match is not None:
            trailing_preference = trailing_preference_match.group(
                "preference"
            ).casefold()
            if trailing_preference == "on-site":
                trailing_preference = "onsite"
            location = _clean_phrase(
                location[: trailing_preference_match.start()]
            )

    preferences_conflict = (
        leading_preference is not None
        and trailing_preference is not None
        and leading_preference != trailing_preference
    )
    work_preference = leading_preference or trailing_preference
    return role or None, location or None, work_preference, preferences_conflict


def _is_ambiguous_engineering_role(role: str | None) -> bool:
    return role is not None and _ENGINEERING_ROLE.fullmatch(role.strip()) is not None


def _is_ambiguous_state_location(location: str | None) -> bool:
    if location is None:
        return False
    parts = [_clean_phrase(part).casefold() for part in location.split(",")]
    if len(parts) > 1 and _country_code_for(parts[-1]) is not None:
        parts.pop()
    return len(parts) == 1 and parts[0] in _US_STATES


def _engineering_specialty_question() -> str:
    return _ENGINEERING_SPECIALTY_QUESTION


def _location_scope_question(location: str) -> str:
    return (
        f"Should I search all of {location} or a specific city within it? "
        "If a city, provide its name."
    )


def _country_code_for(location: str) -> str | None:
    normalized_location = " ".join(location.casefold().split()).strip(" .")
    country_token = normalized_location.rsplit(maxsplit=1)[-1].strip(",")
    if country_token in _COUNTRY_CODES.values():
        return country_token
    for country_name in sorted(_COUNTRY_CODES, key=len, reverse=True):
        if normalized_location == country_name or re.search(
            rf"(?:^|[\s,]){re.escape(country_name)}$",
            normalized_location,
        ):
            return _COUNTRY_CODES[country_name]

    location_parts = [
        _clean_phrase(part).casefold()
        for part in normalized_location.split(",")
    ]
    for part in reversed(location_parts):
        if part in _US_STATES:
            return "us"
        if part in _KNOWN_LOCATION_COUNTRY_CODES:
            return _KNOWN_LOCATION_COUNTRY_CODES[part]
    return None


def _request_constraint_provenance(
    request: str,
    role: str | None,
    location: str | None,
    work_preference: str | None,
    preferences_conflict: bool,
    country_code: str | None,
    optional: dict[str, object],
) -> JobSearchCriteriaProvenance:
    explicit_shape = _has_explicit_request_shape(request)
    role_is_direct = (
        explicit_shape
        and not _is_vague(role, _VAGUE_ROLES)
        and _AMBIGUOUS_ROLE_PREFIX.match(role or "") is None
    )
    location_is_direct = (
        explicit_shape and not _is_vague(location, _VAGUE_LOCATIONS)
    )
    if work_preference is None and not preferences_conflict:
        remote_preference_origin = ConstraintOrigin.PLANNER_DEFAULT
    elif (
        explicit_shape
        and work_preference is not None
        and not preferences_conflict
    ):
        remote_preference_origin = ConstraintOrigin.USER_EXPLICIT
    else:
        remote_preference_origin = ConstraintOrigin.UNKNOWN

    search_terms = optional.get("search_terms", [])
    if not isinstance(search_terms, list):
        search_terms = []
    return JobSearchCriteriaProvenance(
        role=(
            ConstraintOrigin.USER_EXPLICIT
            if role_is_direct
            else ConstraintOrigin.UNKNOWN
        ),
        location=(
            ConstraintOrigin.USER_EXPLICIT
            if location_is_direct
            else ConstraintOrigin.UNKNOWN
        ),
        country_code=(
            ConstraintOrigin.DERIVED
            if location_is_direct and country_code is not None
            else ConstraintOrigin.UNKNOWN
        ),
        seniority=(
            ConstraintOrigin.USER_EXPLICIT
            if "seniority" in optional
            else ConstraintOrigin.UNKNOWN
        ),
        employment_type=(
            ConstraintOrigin.USER_EXPLICIT
            if "employment_type" in optional
            else ConstraintOrigin.UNKNOWN
        ),
        remote_preference=remote_preference_origin,
        currency=(
            ConstraintOrigin.USER_EXPLICIT
            if "currency" in optional
            else ConstraintOrigin.UNKNOWN
        ),
        search_terms=[ConstraintOrigin.USER_EXPLICIT] * len(search_terms),
    )


def intake_node(state: AgentState) -> AgentState:
    """Validate the request and return criteria or focused clarification questions."""
    request = state.get("original_user_request")
    if request is None:
        return {
            "workflow_status": "failed",
            "error": {
                "code": "invalid_request",
                "message": "Original user request is required.",
                "retryable": False,
            },
        }
    if not isinstance(request, str):
        return {
            "workflow_status": "failed",
            "error": {
                "code": "invalid_request",
                "message": "Original user request must be text.",
                "retryable": False,
            },
        }
    if not request.strip():
        return {
            "workflow_status": "failed",
            "error": {
                "code": "invalid_request",
                "message": "Original user request must not be blank.",
                "retryable": False,
            },
        }

    request_for_parsing, optional = _extract_optional_criteria(request)
    role, location, work_preference, preferences_conflict = _extract_request_parts(
        request_for_parsing
    )
    role_is_vague = _is_vague(role, _VAGUE_ROLES)
    role_is_ambiguous = _is_ambiguous_engineering_role(role)
    location_is_vague = _is_vague(location, _VAGUE_LOCATIONS)
    country_code = _country_code_for(location) if location and not location_is_vague else None
    location_scope_is_ambiguous = _is_ambiguous_state_location(location)

    questions: list[str] = []
    if role_is_ambiguous:
        questions.append(_engineering_specialty_question())
    elif role_is_vague:
        questions.append("What job role or role category should I search for?")
    if location_is_vague:
        questions.append("Which city, region, or country should I search in?")
    elif location_scope_is_ambiguous:
        questions.append(_location_scope_question(location or "this state"))
    elif country_code is None:
        questions.append(
            "Which country is this location in? Please provide its two-letter country code."
        )
    if preferences_conflict:
        questions.append(
            "You specified conflicting work preferences. Which preference should I use?"
        )

    criteria_fields: dict[str, object] = {}
    if role is not None and not role_is_vague:
        criteria_fields["role"] = role
    if location is not None and not location_is_vague:
        criteria_fields["location"] = location
    if country_code is not None:
        criteria_fields["country_code"] = country_code
    if work_preference is not None and not preferences_conflict:
        criteria_fields["remote_preference"] = work_preference
    criteria_fields.update(optional)
    provenance = _request_constraint_provenance(
        request_for_parsing,
        role,
        location,
        work_preference,
        preferences_conflict,
        country_code,
        optional,
    )
    criteria_fields["constraint_provenance"] = provenance

    criteria = None
    if (
        {"role", "location", "country_code"}.issubset(criteria_fields)
        and not preferences_conflict
    ):
        criteria = JobSearchCriteria.model_validate(criteria_fields)

    if questions:
        result: AgentState = {
            "clarification_required": True,
            "clarification_questions": questions[:MAX_CLARIFICATION_QUESTIONS],
            "clarification_complete": False,
            "workflow_status": "clarifying",
        }
        if criteria is not None:
            result["validated_criteria"] = criteria
        return result

    assert criteria is not None
    return {
        "validated_criteria": criteria,
        "clarification_required": False,
        "clarification_questions": [],
        "clarification_complete": True,
        "workflow_status": "planning",
    }
