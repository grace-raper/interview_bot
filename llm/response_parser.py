import json

from shared.enums import Rating, RATING_MAP


STRICT_JSON_SUFFIX = (
    "\n\nCRITICAL: Respond with ONLY a valid JSON object. "
    "No markdown code fences, no explanation text, no preamble. "
    "Your response must start with '{' and end with '}'."
)


class LLMParseError(Exception):
    """Raised when an LLM response cannot be parsed into the expected structure."""


def strip_code_fences(raw: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrapping from an LLM response."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()


def parse_json_response(raw: str) -> dict:
    """
    Strip code fences and parse JSON.
    Raises LLMParseError on invalid JSON.
    """
    try:
        return json.loads(strip_code_fences(raw))
    except json.JSONDecodeError as e:
        raise LLMParseError(f"Invalid JSON from LLM: {e}. Raw: {raw[:200]!r}") from e


def parse_rating(value: str) -> Rating:
    """
    Convert a string like "MEETS" to Rating.MEETS.
    Raises LLMParseError if value is not in RATING_MAP.
    """
    upper = str(value).strip().upper()
    if upper not in RATING_MAP:
        raise LLMParseError(
            f"Unknown rating: {value!r}. Expected one of {list(RATING_MAP.keys())}"
        )
    return RATING_MAP[upper]


def validate_justification(value: str) -> str:
    """
    Returns the justification string if non-empty.
    Raises LLMParseError if empty or whitespace-only.
    """
    if not str(value).strip():
        raise LLMParseError("LLM returned empty justification field.")
    return str(value).strip()


def parse_dimension_response(raw: str) -> tuple[Rating, str]:
    """
    Parse a standard dimension response {"score": "...", "justification": "..."}.
    Returns (rating, justification).
    Raises LLMParseError on any failure.
    """
    data = parse_json_response(raw)
    if "score" not in data:
        raise LLMParseError(f"Missing 'score' field. Got keys: {list(data.keys())}")
    if "justification" not in data:
        raise LLMParseError(f"Missing 'justification' field. Got keys: {list(data.keys())}")
    rating = parse_rating(data["score"])
    justification = validate_justification(data["justification"])
    return rating, justification
