from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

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
    years_of_experience: float
    skills: list[str]
    resume_summary: str
    email: str | None = None
    phone: str | None = None


@dataclass
class CVEvaluation:
    dimension_scores: list[DimensionScore]
    weighted_score: float
    all_valid: bool
    evaluated_at: str = datetime.now(tz=timezone.utc).isoformat()

    def score_by_id(self) -> dict[str, DimensionScore]:
        return {d.dimension_id: d for d in self.dimension_scores}
