import pytest

from shared.config import (
    ComponentFloorScores,
    DimensionConfig,
    EvalConfig,
    LLMConfig,
    RecommendationThresholds,
    ScoringConfig,
    load_config,
    validate_config,
)


def test_load_config_default_yaml():
    config = load_config("configs/default.yaml")

    assert isinstance(config, EvalConfig)
    assert config.profile_name == "default"
    assert isinstance(config.llm, LLMConfig)
    assert config.llm.provider == "replicate"
    assert config.llm.model == "openai/gpt-4.1-mini"
    assert config.llm.base_url == "https://api.replicate.com/v1"
    assert config.llm.max_tokens == 2000
    assert config.llm.timeout_seconds == 30
    assert config.llm.max_retries == 2

    assert len(config.cv_dimensions) == 3
    assert len(config.qa_dimensions) == 3
    assert isinstance(config.scoring, ScoringConfig)


def test_validate_config_weight_sums_cv_invalid():
    config = EvalConfig(
        profile_name="test",
        llm=LLMConfig("p", "m", "u", 1, 1, 1),
        cv_dimensions=[
            DimensionConfig("a", "A", "p", 0.6),
            DimensionConfig("b", "B", "p", 0.3),
        ],
        qa_dimensions=[DimensionConfig("q", "Q", "p", 1.0)],
        scoring=_scoring_config(cv_weight=0.5, qa_weight=0.5, floors=(2.0, 2.0)),
    )
    with pytest.raises(ValueError) as exc:
        validate_config(config)
    assert "cv_dimensions weights" in str(exc.value)


def test_validate_config_weight_sums_qa_invalid():
    config = EvalConfig(
        profile_name="test",
        llm=LLMConfig("p", "m", "u", 1, 1, 1),
        cv_dimensions=[DimensionConfig("a", "A", "p", 1.0)],
        qa_dimensions=[
            DimensionConfig("q", "Q", "p", 0.5),
            DimensionConfig("r", "R", "p", 0.6),
        ],
        scoring=_scoring_config(cv_weight=0.5, qa_weight=0.5, floors=(2.0, 2.0)),
    )
    with pytest.raises(ValueError) as exc:
        validate_config(config)
    assert "qa_dimensions weights" in str(exc.value)


def test_validate_config_weight_split_invalid():
    config = EvalConfig(
        profile_name="test",
        llm=LLMConfig("p", "m", "u", 1, 1, 1),
        cv_dimensions=[DimensionConfig("a", "A", "p", 1.0)],
        qa_dimensions=[DimensionConfig("q", "Q", "p", 1.0)],
        scoring=_scoring_config(cv_weight=0.5, qa_weight=0.6, floors=(2.0, 2.0)),
    )
    with pytest.raises(ValueError) as exc:
        validate_config(config)
    assert "scoring.cv_weight" in str(exc.value)


def test_validate_config_duplicate_ids():
    config = EvalConfig(
        profile_name="test",
        llm=LLMConfig("p", "m", "u", 1, 1, 1),
        cv_dimensions=[
            DimensionConfig("a", "A", "p", 0.5),
            DimensionConfig("a", "A2", "p", 0.5),
        ],
        qa_dimensions=[DimensionConfig("q", "Q", "p", 1.0)],
        scoring=_scoring_config(cv_weight=0.5, qa_weight=0.5, floors=(2.0, 2.0)),
    )
    with pytest.raises(ValueError) as exc:
        validate_config(config)
    assert "Duplicate cv_dimension ids" in str(exc.value)


@pytest.mark.parametrize("field,value", [("cv_minimum", 0.5), ("qa_minimum", 5.5)])
def test_validate_config_floor_range(field, value):
    floors = ComponentFloorScores(cv_minimum=2.0, qa_minimum=2.0)
    setattr(floors, field, value)
    config = EvalConfig(
        profile_name="test",
        llm=LLMConfig("p", "m", "u", 1, 1, 1),
        cv_dimensions=[DimensionConfig("a", "A", "p", 1.0)],
        qa_dimensions=[DimensionConfig("q", "Q", "p", 1.0)],
        scoring=ScoringConfig(
            cv_weight=0.5,
            qa_weight=0.5,
            recommendation_thresholds=RecommendationThresholds(4.5, 3.5, 2.5),
            component_floor_scores=floors,
        ),
    )
    with pytest.raises(ValueError) as exc:
        validate_config(config)
    assert "component_floor_scores" in str(exc.value)


def test_validate_config_valid_passes():
    config = load_config("configs/default.yaml")
    validate_config(config)  # should not raise


# helpers
def _scoring_config(cv_weight: float, qa_weight: float, floors: tuple[float, float]) -> ScoringConfig:
    return ScoringConfig(
        cv_weight=cv_weight,
        qa_weight=qa_weight,
        recommendation_thresholds=RecommendationThresholds(4.5, 3.5, 2.5),
        component_floor_scores=ComponentFloorScores(*floors),
    )
