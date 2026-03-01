import asyncio
from datetime import datetime, timezone

from qa_evaluator.dimension_evaluator import evaluate_question_dimension
from qa_evaluator.models import QuestionInput, QuestionEvaluation
from shared.enums import Rating
from shared.models import DimensionScore


async def evaluate_question(question: QuestionInput, config, client, prompt_loader) -> QuestionEvaluation:
    tasks = [
        evaluate_question_dimension(dim, question, client, prompt_loader)
        for dim in config.qa_dimensions
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    dimension_scores: list[DimensionScore] = []
    all_valid = True
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            dim = config.qa_dimensions[i]
            dimension_scores.append(
                _fallback_score(dim, f"[exception: {result}]")
            )
            all_valid = False
        else:
            dimension_scores.append(result)
            if not result.all_valid:
                all_valid = False

    weighted = _weighted_average(dimension_scores)
    return QuestionEvaluation(
        question_id=question.question_id,
        question_text=question.question_text,
        reference_answer=question.reference_answer,
        candidate_answer=question.candidate_answer,
        dimension_scores=dimension_scores,
        weighted_score=weighted,
        all_valid=all_valid,
    )


async def evaluate_all_questions(questions: list[QuestionInput], config, client, prompt_loader) -> list[QuestionEvaluation]:
    tasks = [evaluate_question(q, config, client, prompt_loader) for q in questions]
    return await asyncio.gather(*tasks)


def _weighted_average(scores: list[DimensionScore]) -> float:
    total_weight = sum(s.weight for s in scores)
    if total_weight == 0:
        return 0.0
    return sum(s.weight * s.rating.value for s in scores) / total_weight


def _fallback_score(dim, justification: str) -> DimensionScore:
    return DimensionScore(
        dimension_id=dim.id,
        label=dim.label,
        rating=Rating.ABSENT,
        justification=justification,
        weight=dim.weight,
        all_valid=False,
    )
