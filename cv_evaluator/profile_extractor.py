from __future__ import annotations

from typing import Iterable

from cv_evaluator.models import CVDocument, CandidateProfile
from llm.response_parser import (
    LLMParseError,
    STRICT_JSON_SUFFIX,
    parse_json_response,
    validate_justification,
)


async def extract_profile(cv: CVDocument, client, prompt_loader) -> CandidateProfile:
    """
    Extract a candidate profile from a CV via LLM, with one retry appending STRICT_JSON_SUFFIX.
    Raises LLMParseError after two failed attempts.
    """

    system = prompt_loader.load("cv_profile")
    user = f"CV:\n{cv.content}"

    for attempt in range(2):
        raw = await client.complete(system, user if attempt == 0 else user + STRICT_JSON_SUFFIX)
        try:
            data = parse_json_response(raw)
            return _build_profile(data)
        except (LLMParseError, KeyError, ValueError, TypeError) as e:
            if attempt == 1:
                raise LLMParseError(f"Profile extraction failed after 2 attempts: {e}") from e
            # retry

    raise LLMParseError("Profile extraction failed after retries")


def _build_profile(data: dict) -> CandidateProfile:
    name = data["name"]
    current_job_title = data["current_job_title"]
    years = _extract_years_experience(data)
    skills = _validate_skills_list(data)
    summary = validate_justification(_first_present(data, ["resume_summary", "summary"]))
    email = data.get("email")
    phone = data.get("phone")

    return CandidateProfile(
        name=name,
        current_job_title=current_job_title,
        years_of_experience=years,
        skills=skills,
        resume_summary=summary,
        email=email,
        phone=phone,
    )


def _extract_years_experience(data: dict) -> float:
    value = _first_present(data, ["years_of_experience", "years_experience"])
    try:
        return float(value)
    except (ValueError, TypeError) as e:
        raise LLMParseError(f"Invalid years_of_experience value: {value!r}") from e


def _validate_skills_list(data: dict) -> list[str]:
    skills_val = _first_present(data, ["skills", "core_skills"])
    if not isinstance(skills_val, Iterable) or isinstance(skills_val, (str, bytes)):
        raise LLMParseError("skills must be a list of strings")
    skills: list[str] = []
    for item in skills_val:
        if not isinstance(item, str) or not item.strip():
            raise LLMParseError("skills must contain non-empty strings")
        skills.append(item.strip())
    return skills


def _first_present(data: dict, keys: list[str]):
    for key in keys:
        if key in data:
            return data[key]
    raise LLMParseError(f"Missing required field; expected one of {keys}")
