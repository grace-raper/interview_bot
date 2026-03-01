import pytest

from qa_evaluator.dimension_evaluator import evaluate_question_dimension
from qa_evaluator.models import QuestionInput
from shared.enums import Rating


class DummyDim:
    def __init__(self, dim_id, label, weight, prompt_key):
        self.id = dim_id
        self.label = label
        self.weight = weight
        self.prompt_key = prompt_key


def make_question():
    return QuestionInput(
        question_id="q1",
        question_text="Explain event-driven architecture",
        reference_answer="Uses events, producers, consumers",
        candidate_answer="It uses events",
    )


@pytest.mark.asyncio
async def test_happy_path(mock_client, prompt_loader):
    dim = DummyDim("knowledge", "Knowledge", 0.5, "qa_knowledge")
    mock_client.complete.side_effect = ['{"score": "MEETS", "justification": "ok"}']

    result = await evaluate_question_dimension(dim, make_question(), mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.justification == "ok"
    assert result.all_valid is True
    assert result.weight == 0.5


@pytest.mark.asyncio
async def test_retry_then_success(mock_client, prompt_loader):
    dim = DummyDim("reasoning", "Reasoning", 0.4, "qa_reasoning")
    calls = []

    async def side_effect(system_prompt, user_prompt):
        calls.append(user_prompt)
        if len(calls) == 1:
            return "{"  # invalid JSON
        return '{"score": "EXCEEDS", "justification": "great"}'

    mock_client.complete.side_effect = side_effect

    result = await evaluate_question_dimension(dim, make_question(), mock_client, prompt_loader)

    assert len(calls) == 2
    assert result.rating is Rating.EXCEEDS
    assert result.all_valid is True


@pytest.mark.asyncio
async def test_both_attempts_fail(mock_client, prompt_loader):
    dim = DummyDim("communication", "Communication", 0.3, "qa_communication")
    mock_client.complete.side_effect = ["{", "{"]

    result = await evaluate_question_dimension(dim, make_question(), mock_client, prompt_loader)

    assert result.all_valid is False
    assert result.rating is Rating.ABSENT
    assert result.justification.startswith("[parse_error")


@pytest.mark.asyncio
async def test_unknown_rating_triggers_retry(mock_client, prompt_loader):
    dim = DummyDim("knowledge", "Knowledge", 0.5, "qa_knowledge")
    mock_client.complete.side_effect = [
        '{"score": "UNKNOWN", "justification": "??"}',
        '{"score": "MEETS", "justification": "ok"}',
    ]

    result = await evaluate_question_dimension(dim, make_question(), mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.all_valid is True


@pytest.mark.asyncio
async def test_empty_justification_triggers_retry(mock_client, prompt_loader):
    dim = DummyDim("communication", "Communication", 0.3, "qa_communication")
    mock_client.complete.side_effect = [
        '{"score": "MEETS", "justification": ""}',
        '{"score": "MEETS", "justification": "clear"}',
    ]

    result = await evaluate_question_dimension(dim, make_question(), mock_client, prompt_loader)

    assert result.rating is Rating.MEETS
    assert result.justification == "clear"
    assert result.all_valid is True
