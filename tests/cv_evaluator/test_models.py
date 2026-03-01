from cv_evaluator.models import CVDocument, JobDescription, CandidateProfile, CVEvaluation
from shared.enums import Recommendation, Rating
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
        years_experience=6.0,
        core_skills=["Go", "Python"],
        education="BSc CS",
        summary="Backend engineer",
    )
    assert profile.name == "Jane Doe"
    assert profile.years_experience == 6.0
    assert profile.core_skills == ["Go", "Python"]


def test_cv_evaluation_defaults_and_fields():
    exp = DimensionScore("experience", "Experience", Rating.MEETS, "good", 0.4, True)
    skills = DimensionScore("skills", "Skills", Rating.MEETS, "good", 0.4, True)
    edu = DimensionScore("education", "Education", Rating.MEETS, "good", 0.2, True)

    cv_eval = CVEvaluation(
        experience=exp,
        skills=skills,
        education=edu,
        weighted_score=4.0,
        all_valid=True,
        recommendation=Recommendation.PROCEED,
    )

    assert cv_eval.weighted_score == 4.0
    assert cv_eval.all_valid is True
    assert cv_eval.experience is exp
    assert cv_eval.recommendation is Recommendation.PROCEED
    # evaluated_at should be a non-empty ISO string
    assert "T" in cv_eval.evaluated_at
