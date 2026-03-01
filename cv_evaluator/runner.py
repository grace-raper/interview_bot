import asyncio
from datetime import datetime, timezone

from cv_evaluator.dimension_evaluator import evaluate_cv_dimension
from cv_evaluator.models import CVDocument, JobDescription, CVEvaluation
from shared.enums import Rating
from shared.models import DimensionScore


async def evaluate_cv(cv: CVDocument, jd: JobDescription, config, client, prompt_loader) -> CVEvaluation:
    tasks = [
        evaluate_cv_dimension(dim, cv, jd, client, prompt_loader)
        for dim in config.cv_dimensions
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    dimension_scores: list[DimensionScore] = []
    all_valid = True
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            dim = config.cv_dimensions[i]
            dimension_scores.append(
                _fallback_score(dim, f"[exception: {result}]")
            )
            all_valid = False
        else:
            dimension_scores.append(result)
            if not result.all_valid:
                all_valid = False

    weighted = _weighted_average(dimension_scores)
    return CVEvaluation(
        dimension_scores=dimension_scores,
        weighted_score=weighted,
        all_valid=all_valid,
        evaluated_at=datetime.now(tz=timezone.utc).isoformat(),
    )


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
