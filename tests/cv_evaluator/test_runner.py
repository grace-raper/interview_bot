import pytest

from cv_evaluator.runner import evaluate_cv
from cv_evaluator.models import CVDocument, JobDescription
from shared.enums import Rating


class DummyDim:
    def __init__(self, dim_id, label, weight, prompt_key):
        self.id = dim_id
        self.label = label
        self.weight = weight
        self.prompt_key = prompt_key


class DummyConfig:
    def __init__(self, dims):
        self.cv_dimensions = dims


@pytest.mark.asyncio
async def test_runner_happy_path(mock_client, prompt_loader, sample_cv, sample_jd):
    dims = [
        DummyDim("experience", "Experience", 0.5, "cv_experience"),
        DummyDim("skills", "Skills", 0.5, "cv_skills"),
    ]
    config = DummyConfig(dims)
    mock_client.complete.side_effect = [
        '{"score": "MEETS", "justification": "ok"}',
        '{"score": "EXCEEDS", "justification": "great"}',
    ]

    result = await evaluate_cv(sample_cv, sample_jd, config, mock_client, prompt_loader)

    assert result.all_valid is True
    scores = result.score_by_id()
    assert scores["experience"].rating is Rating.MEETS
    assert scores["skills"].rating is Rating.EXCEEDS
    assert result.weighted_score > 0


@pytest.mark.asyncio
async def test_runner_handles_exception(mock_client, prompt_loader, sample_cv, sample_jd):
    dims = [DummyDim("skills", "Skills", 1.0, "cv_skills")]
    config = DummyConfig(dims)

    async def side_effect(*args, **kwargs):
        raise RuntimeError("boom")

    mock_client.complete.side_effect = side_effect

    result = await evaluate_cv(sample_cv, sample_jd, config, mock_client, prompt_loader)

    assert result.all_valid is False
    scores = result.score_by_id()
    assert scores["skills"].rating is Rating.ABSENT
    assert scores["skills"].justification.startswith("[exception:")
