from shared.enums import Rating
from shared.models import DimensionScore


def test_dimension_score_constructs():
    score = DimensionScore(
        dimension_id="knowledge",
        label="Knowledge",
        rating=Rating.MEETS,
        justification="Solid understanding",
        weight=0.4,
        all_valid=True,
    )

    assert score.dimension_id == "knowledge"
    assert score.label == "Knowledge"
    assert score.rating is Rating.MEETS
    assert score.justification == "Solid understanding"
    assert score.weight == 0.4
    assert score.all_valid is True


def test_dimension_score_equality():
    a = DimensionScore("exp", "Experience", Rating.EXCEEDS, "Great", 0.5, True)
    b = DimensionScore("exp", "Experience", Rating.EXCEEDS, "Great", 0.5, True)
    c = DimensionScore("exp", "Experience", Rating.MEETS, "Good", 0.5, True)

    assert a == b
    assert a != c
