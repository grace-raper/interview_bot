import pytest

from candidate_evaluator.compiler import compile_evaluation
from candidate_evaluator.models import CandidateEvaluation
from cv_evaluator.models import CandidateProfile, CVDocument, JobDescription, CVEvaluation
from qa_evaluator.models import QuestionEvaluation
from shared.enums import Rating, Recommendation
from shared.models import DimensionScore


def _cv_eval(score: float, all_valid: bool = True) -> CVEvaluation:
    dims = [
        DimensionScore("experience", "Experience", Rating.MEETS, "ok", 0.5, all_valid),
        DimensionScore("skills", "Skills", Rating.MEETS, "ok", 0.5, all_valid),
    ]
    return CVEvaluation(dimension_scores=dims, weighted_score=score, all_valid=all_valid)


def _question_eval(score: float, all_valid: bool = True) -> QuestionEvaluation:
    dims = [DimensionScore("knowledge", "Knowledge", Rating.MEETS, "ok", 1.0, all_valid)]
    return QuestionEvaluation(
        question_id="q1",
        question_text="What is a queue?",
        reference_answer="A FIFO structure",
        candidate_answer="Stores items",
        dimension_scores=dims,
        weighted_score=score,
        all_valid=all_valid,
    )


def _profile():
    return CandidateProfile(
        name="Jane Doe",
        current_job_title="Senior Backend Engineer",
        years_of_experience=6.0,
        skills=["Go", "Python"],
        resume_summary="Backend engineer",
    )


def _docs():
    return CVDocument("cv"), JobDescription("jd")


@pytest.mark.asyncio
async def test_compile_evaluation_happy_path(default_config, prompt_loader, mock_client):
    profile = _profile()
    cv_doc, jd_doc = _docs()
    cv_eval = _cv_eval(score=3.0, all_valid=True)
    q_evals = [
        _question_eval(score=4.0, all_valid=True),
        _question_eval(score=4.0, all_valid=True),
        _question_eval(score=4.0, all_valid=True),
        _question_eval(score=4.0, all_valid=True),
        _question_eval(score=4.0, all_valid=True),
    ]

    result = await compile_evaluation(profile, cv_doc, jd_doc, cv_eval, q_evals, default_config, prompt_loader, mock_client)

    assert isinstance(result, CandidateEvaluation)
    assert result.is_complete_session is True
    assert result.cv_score == pytest.approx(3.0)
    assert result.qa_score == pytest.approx(4.0)
    assert result.overall_score == pytest.approx(0.4 * result.cv_score + 0.6 * result.qa_score)
    assert result.recommendation is Recommendation.PROCEED or result.recommendation is Recommendation.STRONG_PROCEED
    assert result.all_valid is True
    assert result.strengths  # summary filled from mock client
    assert result.prompt_version == prompt_loader.active_version()
    assert result.config_profile_name == default_config.profile_name


@pytest.mark.asyncio
async def test_summary_failure_sets_flags_and_all_valid(default_config, prompt_loader, mock_client):
    profile = _profile()
    cv_doc, jd_doc = _docs()
    cv_eval = _cv_eval(score=3.0, all_valid=True)
    q_evals = [_question_eval(score=4.0, all_valid=True)]

    async def side_effect(system_prompt, user_prompt):
        return "{"  # invalid JSON both attempts

    mock_client.complete.side_effect = side_effect

    result = await compile_evaluation(profile, cv_doc, jd_doc, cv_eval, q_evals, default_config, prompt_loader, mock_client)

    assert result.all_valid is False
    assert result.flags == ["[summary generation failed]"]


@pytest.mark.asyncio
async def test_overall_recommendation_thresholds(default_config, prompt_loader, mock_client):
    profile = _profile()
    cv_doc, jd_doc = _docs()

    # overall = 0.4*5 + 0.6*5 = 5.0 -> STRONG_PROCEED
    cv_eval = _cv_eval(score=5.0, all_valid=True)
    q_evals = [_question_eval(score=5.0, all_valid=True)]
    res = await compile_evaluation(profile, cv_doc, jd_doc, cv_eval, q_evals, default_config, prompt_loader, mock_client)
    assert res.recommendation is Recommendation.STRONG_PROCEED

    # floor override: low cv_score
    cv_bad = _cv_eval(score=1.5, all_valid=True)
    res2 = await compile_evaluation(profile, cv_doc, jd_doc, cv_bad, q_evals, default_config, prompt_loader, mock_client)
    assert res2.recommendation is Recommendation.REJECT
    assert res2.all_valid is True  # summary still valid


@pytest.mark.asyncio
async def test_empty_questions_raises(default_config, prompt_loader, mock_client):
    profile = _profile()
    cv_doc, jd_doc = _docs()
    cv_eval = _cv_eval(score=3.0, all_valid=True)
    with pytest.raises(ValueError):
        await compile_evaluation(profile, cv_doc, jd_doc, cv_eval, [], default_config, prompt_loader, mock_client)
