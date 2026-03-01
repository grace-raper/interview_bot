from dataclasses import dataclass, field
from datetime import datetime, timezone

from shared.enums import Recommendation
from shared.models import DimensionScore


@dataclass
class CVDocument:
    content: str


@dataclass
class JobDescription:
    content: str


@dataclass
class CandidateProfile:
    name: str
    current_job_title: str
    years_experience: float
    core_skills: list[str]
    education: str
    summary: str


@dataclass
class CVEvaluation:
    experience: DimensionScore
    skills: DimensionScore
    education: DimensionScore
    weighted_score: float
    all_valid: bool
    evaluated_at: str = field(default_factory=lambda: datetime.now(tz=timezone.utc).isoformat())
    recommendation: Recommendation | None = None
