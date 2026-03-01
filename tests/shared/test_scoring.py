from shared.enums import Rating, Recommendation
from shared.models import DimensionScore
from shared.config import ScoringConfig, RecommendationThresholds, ComponentFloorScores
from shared.scoring import rating_to_score, weighted_average, resolve_recommendation


def test_rating_to_score():
    assert rating_to_score(Rating.EXCEEDS) == 5.0


def test_weighted_average():
    scores = [
        DimensionScore("a", "A", Rating.MEETS, "", 0.6, True),
        DimensionScore("b", "B", Rating.EXCEEDS, "", 0.4, True),
    ]
    assert weighted_average(scores) == 4.4


def test_resolve_recommendation_thresholds():
    scoring = _scoring_config(cv_weight=0.4, qa_weight=0.6)

    assert resolve_recommendation(4.6, 4.0, 4.0, scoring) is Recommendation.STRONG_PROCEED
    assert resolve_recommendation(3.8, 3.8, 3.8, scoring) is Recommendation.PROCEED
    assert resolve_recommendation(2.8, 2.8, 2.8, scoring) is Recommendation.HOLD
    assert resolve_recommendation(2.0, 2.0, 2.0, scoring) is Recommendation.REJECT


def test_resolve_recommendation_floor_check():
    scoring = _scoring_config(cv_weight=0.4, qa_weight=0.6)
    assert resolve_recommendation(4.6, 1.9, 4.0, scoring) is Recommendation.REJECT
    assert resolve_recommendation(4.6, 4.0, 1.9, scoring) is Recommendation.REJECT


# helpers

def _scoring_config(cv_weight: float, qa_weight: float) -> ScoringConfig:
    return ScoringConfig(
        cv_weight=cv_weight,
        qa_weight=qa_weight,
        recommendation_thresholds=RecommendationThresholds(4.5, 3.5, 2.5),
        component_floor_scores=ComponentFloorScores(cv_minimum=2.0, qa_minimum=2.0),
    )
