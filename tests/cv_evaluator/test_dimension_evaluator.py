import pytest

from cv_evaluator.dimension_evaluator import evaluate_cv_dimension
from cv_evaluator.models import CVDocument, JobDescription
from llm.response_parser import STRICT_JSON_SUFFIX
from shared.enums import Rating


class DummyDimension:
    def __init__(self, dim_id, label, weight, prompt_key):
        self.id = dim_id
        self.label = label
        self.weight = weight
        self.prompt_key = prompt_key


@pytest.mark.asyncio
async def test_happy_path(mock_client, prompt_loader, sample_cv, sample_jd):
    dim = DummyDimension("skills", "Skills", 0.4, "cv_skills")
    mock_client.complete.side_effect = [
        '{"score": "MEETS", "justification": "Aligned"}'
    ]

    result = await evaluate_cv_dimension(dim, sample_cv, sample_jd, mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.justification == "Aligned"
    assert result.weight == 0.4
    assert result.all_valid is True


@pytest.mark.asyncio
async def test_retry_then_success(mock_client, prompt_loader, sample_cv, sample_jd):
    dim = DummyDimension("experience", "Experience", 0.5, "cv_experience")
    calls = []

    async def side_effect(system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            return "{"  # invalid JSON
        return '{"score": "EXCEEDS", "justification": "Great"}'

    mock_client.complete.side_effect = side_effect

    result = await evaluate_cv_dimension(dim, sample_cv, sample_jd, mock_client, prompt_loader)

    assert len(calls) == 2
    assert result.rating is Rating.EXCEEDS
    assert result.all_valid is True


@pytest.mark.asyncio
async def test_both_attempts_fail(mock_client, prompt_loader, sample_cv, sample_jd):
    dim = DummyDimension("education", "Education", 0.2, "cv_education")
    mock_client.complete.side_effect = ["{" , "{"]

    result = await evaluate_cv_dimension(dim, sample_cv, sample_jd, mock_client, prompt_loader)

    assert result.all_valid is False
    assert result.rating is Rating.ABSENT
    assert result.justification.startswith("[parse_error")


@pytest.mark.asyncio
async def test_unknown_rating_triggers_retry(mock_client, prompt_loader, sample_cv, sample_jd):
    dim = DummyDimension("skills", "Skills", 0.4, "cv_skills")
    mock_client.complete.side_effect = [
        '{"score": "UNKNOWN", "justification": "??"}',
        '{"score": "MEETS", "justification": "Ok"}',
    ]

    result = await evaluate_cv_dimension(dim, sample_cv, sample_jd, mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.all_valid is True


@pytest.mark.asyncio
async def test_empty_justification_triggers_retry(mock_client, prompt_loader, sample_cv, sample_jd):
    dim = DummyDimension("skills", "Skills", 0.4, "cv_skills")
    mock_client.complete.side_effect = [
        '{"score": "MEETS", "justification": ""}',
        '{"score": "MEETS", "justification": "Ok"}',
    ]

    result = await evaluate_cv_dimension(dim, sample_cv, sample_jd, mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.justification == "Ok"
    assert result.all_valid is True
