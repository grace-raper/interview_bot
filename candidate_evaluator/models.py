from dataclasses import dataclass, field
from datetime import datetime, timezone

from cv_evaluator.models import CandidateProfile, CVDocument, JobDescription, CVEvaluation
from qa_evaluator.models import QuestionEvaluation
from shared.enums import Recommendation


@dataclass
class CandidateEvaluation:
    # Input passthrough
    candidate_profile: CandidateProfile
    cv: CVDocument
    job_description: JobDescription

    # Component evaluations
    cv_evaluation: CVEvaluation
    question_evaluations: list[QuestionEvaluation]

    # Computed scores
    cv_score: float
    qa_score: float
    overall_score: float
    recommendation: Recommendation

    # Qualitative fields
    strengths: list[str]
    areas_for_growth: list[str]
    flags: list[str]

    # Metadata
    is_complete_session: bool
    all_valid: bool
    prompt_version: str
    config_profile_name: str
    evaluated_at: str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())
