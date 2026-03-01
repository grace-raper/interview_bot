from __future__ import annotations

from cv_evaluator.models import CVDocument, JobDescription
from llm.response_parser import LLMParseError, STRICT_JSON_SUFFIX, parse_dimension_response
from shared.enums import Rating
from shared.models import DimensionScore


async def evaluate_cv_dimension(dimension, cv: CVDocument, jd: JobDescription, client, prompt_loader) -> DimensionScore:
    system = prompt_loader.load(dimension.prompt_key)
    user = f"Job Description:\n{jd.content}\n\nCandidate CV:\n{cv.content}"

    for attempt in range(2):
        raw = await client.complete(system, user if attempt == 0 else user + STRICT_JSON_SUFFIX)
        try:
            rating, justification = parse_dimension_response(raw)
            return DimensionScore(
                dimension_id=dimension.id,
                label=dimension.label,
                rating=rating,
                justification=justification,
                weight=dimension.weight,
                all_valid=True,
            )
        except LLMParseError:
            if attempt == 1:
                return DimensionScore(
                    dimension_id=dimension.id,
                    label=dimension.label,
                    rating=Rating.ABSENT,
                    justification="[parse_error: see logs]",
                    weight=dimension.weight,
                    all_valid=False,
                )
            # else retry

    return DimensionScore(
        dimension_id=dimension.id,
        label=dimension.label,
        rating=Rating.ABSENT,
        justification="[parse_error: retries exhausted]",
        weight=dimension.weight,
        all_valid=False,
    )
