import pytest

from cv_evaluator.models import CVDocument, CandidateProfile
from cv_evaluator.profile_extractor import extract_profile, _validate_skills_list
from llm.response_parser import LLMParseError


PROFILE_JSON = (
    '{"name": "Jane Doe", "current_job_title": "Senior Backend Engineer", '
    '"years_of_experience": 6, "skills": ["Go", "Python"], '
    '"resume_summary": "Backend engineer", "email": "jane@example.com"}'
)


@pytest.mark.asyncio
async def test_extract_profile_happy_path(mock_client, prompt_loader):
    mock_client.complete.side_effect = [PROFILE_JSON]
    cv = CVDocument("Sample CV")
    result = await extract_profile(cv, None, mock_client, prompt_loader)
    assert isinstance(result, CandidateProfile)
    assert result.name == "Jane Doe"
    assert result.years_of_experience == 6
    assert result.skills == ["Go", "Python"]


@pytest.mark.asyncio
async def test_extract_profile_retry_then_success(mock_client, prompt_loader):
    calls = []

    async def side_effect(system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            return "{"  # invalid JSON
        return PROFILE_JSON

    mock_client.complete.side_effect = side_effect

    cv = CVDocument("Sample CV")
    result = await extract_profile(cv, None, mock_client, prompt_loader)
    assert len(calls) == 2
    assert result.name == "Jane Doe"


@pytest.mark.asyncio
async def test_extract_profile_fails_after_retries(mock_client, prompt_loader):
    async def side_effect(system_prompt, user_prompt):
        return "{"  # always invalid

    mock_client.complete.side_effect = side_effect
    cv = CVDocument("Sample CV")
    with pytest.raises(LLMParseError):
        await extract_profile(cv, None, mock_client, prompt_loader)


def test_validate_skills_errors_on_invalid():
    data = {"skills": "python"}
    with pytest.raises(LLMParseError):
        _validate_skills_list(data)

    data2 = {"skills": ["", "python"]}
    with pytest.raises(LLMParseError):
        _validate_skills_list(data2)
