from dataclasses import dataclass

from shared.models import DimensionScore


@dataclass
class QuestionInput:
    question_id: str
    question_text: str
    reference_answer: str
    candidate_answer: str


@dataclass
class QuestionEvaluation:
    question_id: str
    question_text: str
    reference_answer: str
    candidate_answer: str
    dimension_scores: list[DimensionScore]
    weighted_score: float
    all_valid: bool

    def score_by_id(self) -> dict[str, DimensionScore]:
        return {d.dimension_id: d for d in self.dimension_scores}
