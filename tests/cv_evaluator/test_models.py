from cv_evaluator.models import CVDocument, JobDescription, CandidateProfile, CVEvaluation
from shared.enums import Rating
from shared.models import DimensionScore


def test_cv_document_and_jd():
    cv = CVDocument("cv text")
    jd = JobDescription("jd text")
    assert cv.content == "cv text"
    assert jd.content == "jd text"


def test_candidate_profile_fields():
    profile = CandidateProfile(
        name="Jane Doe",
        current_job_title="Senior Backend Engineer",
        years_of_experience=6.0,
        skills=["Go", "Python"],
        resume_summary="Backend engineer",
        email="jane@example.com",
        phone="123",
    )
    assert profile.name == "Jane Doe"
    assert profile.years_of_experience == 6.0
    assert profile.skills == ["Go", "Python"]
    assert profile.resume_summary == "Backend engineer"
    assert profile.email == "jane@example.com"
    assert profile.phone == "123"


def test_cv_evaluation_defaults_and_fields():
    exp = DimensionScore("experience", "Experience", Rating.MEETS, "good", 0.4, True)
    skills = DimensionScore("skills", "Skills", Rating.MEETS, "good", 0.4, True)
    edu = DimensionScore("education", "Education", Rating.MEETS, "good", 0.2, True)

    cv_eval = CVEvaluation(
        dimension_scores=[exp, skills, edu],
        weighted_score=4.0,
        all_valid=True,
    )

    assert cv_eval.weighted_score == 4.0
    assert cv_eval.all_valid is True
    assert cv_eval.score_by_id()["experience"] is exp
    assert cv_eval.score_by_id()["skills"] is skills
    assert "T" in cv_eval.evaluated_at
