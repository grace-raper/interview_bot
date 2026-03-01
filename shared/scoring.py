from shared.enums import Rating, Recommendation
from shared.models import DimensionScore
from shared.config import ScoringConfig


def rating_to_score(rating: Rating) -> float:
    return float(rating.value)


def weighted_average(scores: list[DimensionScore]) -> float:
    return sum(rating_to_score(d.rating) * d.weight for d in scores)


def resolve_recommendation(
    overall_score: float,
    cv_score: float,
    qa_score: float,
    scoring_config: ScoringConfig,
) -> Recommendation:
    floors = scoring_config.component_floor_scores
    if cv_score < floors.cv_minimum or qa_score < floors.qa_minimum:
        return Recommendation.REJECT

    thresholds = scoring_config.recommendation_thresholds
    if overall_score >= thresholds.strong_proceed:
        return Recommendation.STRONG_PROCEED
    if overall_score >= thresholds.proceed:
        return Recommendation.PROCEED
    if overall_score >= thresholds.hold:
        return Recommendation.HOLD
    return Recommendation.REJECT
