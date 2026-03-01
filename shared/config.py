from dataclasses import dataclass
from typing import Optional

import yaml


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str
    max_tokens: int
    timeout_seconds: int
    max_retries: int


@dataclass
class DimensionConfig:
    id: str
    label: str
    prompt_key: str
    weight: float


@dataclass
class RecommendationThresholds:
    strong_proceed: float
    proceed: float
    hold: float


@dataclass
class ComponentFloorScores:
    cv_minimum: float
    qa_minimum: float


@dataclass
class ScoringConfig:
    cv_weight: float
    qa_weight: float
    recommendation_thresholds: RecommendationThresholds
    component_floor_scores: ComponentFloorScores


@dataclass
class EvalConfig:
    profile_name: str
    llm: LLMConfig
    cv_dimensions: list[DimensionConfig]
    qa_dimensions: list[DimensionConfig]
    scoring: ScoringConfig


def load_config(path: str) -> EvalConfig:
    """Load and validate a YAML config file. Raises ValueError on invalid config."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    config = _build_config(raw)
    validate_config(config)
    return config


def _build_config(raw: dict) -> EvalConfig:
    llm = raw.get("llm", {})
    scoring = raw.get("scoring", {})

    recommendation_thresholds = RecommendationThresholds(**scoring.get("recommendation_thresholds", {}))
    component_floor_scores = ComponentFloorScores(**scoring.get("component_floor_scores", {}))
    scoring_config = ScoringConfig(
        cv_weight=scoring["cv_weight"],
        qa_weight=scoring["qa_weight"],
        recommendation_thresholds=recommendation_thresholds,
        component_floor_scores=component_floor_scores,
    )

    cv_dimensions = [DimensionConfig(**d) for d in raw.get("cv_dimensions", [])]
    qa_dimensions = [DimensionConfig(**d) for d in raw.get("qa_dimensions", [])]

    llm_config = LLMConfig(**llm)

    return EvalConfig(
        profile_name=raw["profile_name"],
        llm=llm_config,
        cv_dimensions=cv_dimensions,
        qa_dimensions=qa_dimensions,
        scoring=scoring_config,
    )


def validate_config(config: EvalConfig) -> None:
    """
    Raises ValueError with a descriptive message if config is invalid.
    Called automatically by load_config().
    """
    cv_sum = sum(d.weight for d in config.cv_dimensions)
    if abs(cv_sum - 1.0) > 0.001:
        raise ValueError(f"cv_dimensions weights must sum to 1.0, got {cv_sum:.4f}")

    qa_sum = sum(d.weight for d in config.qa_dimensions)
    if abs(qa_sum - 1.0) > 0.001:
        raise ValueError(f"qa_dimensions weights must sum to 1.0, got {qa_sum:.4f}")

    split_sum = config.scoring.cv_weight + config.scoring.qa_weight
    if abs(split_sum - 1.0) > 0.001:
        raise ValueError(
            f"scoring.cv_weight + scoring.qa_weight must equal 1.0, got {split_sum:.4f}"
        )

    cv_ids = [d.id for d in config.cv_dimensions]
    if len(cv_ids) != len(set(cv_ids)):
        raise ValueError(f"Duplicate cv_dimension ids: {cv_ids}")
    qa_ids = [d.id for d in config.qa_dimensions]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"Duplicate qa_dimension ids: {qa_ids}")

    floors = config.scoring.component_floor_scores
    for name, val in [("cv_minimum", floors.cv_minimum), ("qa_minimum", floors.qa_minimum)]:
        if not (1.0 <= val <= 5.0):
            raise ValueError(f"component_floor_scores.{name} must be in [1.0, 5.0], got {val}")
