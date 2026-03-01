from candidate_evaluator.models import CandidateEvaluation
from cv_evaluator.models import CandidateProfile, CVDocument, JobDescription, CVEvaluation
from qa_evaluator.models import QuestionEvaluation
from shared.enums import Rating, Recommendation
from shared.models import DimensionScore


def _cv_eval():
    ds = [
        DimensionScore("experience", "Experience", Rating.MEETS, "ok", 0.5, True),
        DimensionScore("skills", "Skills", Rating.EXCEEDS, "great", 0.5, True),
    ]
    return CVEvaluation(dimension_scores=ds, weighted_score=4.5, all_valid=True)


def _question_eval():
    q_scores = [
        DimensionScore("knowledge", "Knowledge", Rating.MEETS, "ok", 0.5, True),
        DimensionScore("reasoning", "Reasoning", Rating.APPROACHING, "some", 0.3, True),
        DimensionScore("communication", "Communication", Rating.EXCEEDS, "clear", 0.2, True),
    ]
    return QuestionEvaluation(
        question_id="q1",
        question_text="What is a queue?",
        reference_answer="A FIFO data structure",
        candidate_answer="Stores items",
        dimension_scores=q_scores,
        weighted_score=4.0,
        all_valid=True,
    )


def test_candidate_evaluation_fields():
    profile = CandidateProfile(
        name="Jane Doe",
        current_job_title="Senior Backend Engineer",
        years_of_experience=6.0,
        skills=["Go", "Python"],
        resume_summary="Backend engineer",
    )
    cv = CVDocument("cv text")
    jd = JobDescription("jd text")
    cv_eval = _cv_eval()
    q_eval = _question_eval()

    candidate_eval = CandidateEvaluation(
        candidate_profile=profile,
        cv=cv,
        job_description=jd,
        cv_evaluation=cv_eval,
        question_evaluations=[q_eval],
        cv_score=4.5,
        qa_score=4.0,
        overall_score=4.25,
        recommendation=Recommendation.PROCEED,
        strengths=["Backend scale"],
        areas_for_growth=["More leadership"],
        flags=[],
        is_complete_session=True,
        all_valid=True,
        prompt_version="v1",
        config_profile_name="default",
    )

    assert candidate_eval.candidate_profile is profile
    assert candidate_eval.cv is cv
    assert candidate_eval.job_description is jd
    assert candidate_eval.cv_score == 4.5
    assert candidate_eval.qa_score == 4.0
    assert candidate_eval.overall_score == 4.25
    assert candidate_eval.recommendation is Recommendation.PROCEED
    assert candidate_eval.is_complete_session is True
    assert candidate_eval.all_valid is True
    assert candidate_eval.prompt_version == "v1"
    assert candidate_eval.config_profile_name == "default"
    assert "T" in candidate_eval.evaluated_at
