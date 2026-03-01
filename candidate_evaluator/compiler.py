from __future__ import annotations

from datetime import datetime, timezone

from cv_evaluator.models import CVEvaluation
from llm.response_parser import LLMParseError, STRICT_JSON_SUFFIX, parse_json_response
from qa_evaluator.models import QuestionEvaluation
from shared.enums import Recommendation
from shared.scoring import resolve_recommendation
from shared.config import EvalConfig

from candidate_evaluator.models import CandidateEvaluation, CandidateProfile, CVDocument, JobDescription


async def compile_evaluation(
    candidate_profile: CandidateProfile,
    cv: CVDocument,
    jd: JobDescription,
    cv_evaluation: CVEvaluation,
    question_evaluations: list[QuestionEvaluation],
    config: EvalConfig,
    prompt_loader,
    client,
) -> CandidateEvaluation:
    if not question_evaluations:
        raise ValueError("question_evaluations cannot be empty")

    cv_score = cv_evaluation.weighted_score
    qa_score = sum(q.weighted_score for q in question_evaluations) / len(question_evaluations)
    overall_score = config.scoring.cv_weight * cv_score + config.scoring.qa_weight * qa_score
    recommendation = resolve_recommendation(overall_score, cv_score, qa_score, config.scoring)

    strengths, areas_for_growth, flags, summary_valid = await _summarize(candidate_profile, cv_evaluation, question_evaluations, prompt_loader, client)

    is_complete_session = len(question_evaluations) == 5
    all_valid = cv_evaluation.all_valid and all(q.all_valid for q in question_evaluations) and summary_valid

    return CandidateEvaluation(
        candidate_profile=candidate_profile,
        cv=cv,
        job_description=jd,
        cv_evaluation=cv_evaluation,
        question_evaluations=question_evaluations,
        cv_score=cv_score,
        qa_score=qa_score,
        overall_score=overall_score,
        recommendation=recommendation,
        strengths=strengths,
        areas_for_growth=areas_for_growth,
        flags=flags,
        is_complete_session=is_complete_session,
        all_valid=all_valid,
        prompt_version=prompt_loader.active_version(),
        config_profile_name=config.profile_name,
        evaluated_at=datetime.now(tz=timezone.utc).isoformat(),
    )


async def _summarize(candidate_profile, cv_evaluation, question_evaluations, prompt_loader, client):
    system = prompt_loader.load("candidate_summary")
    user = _build_summary_prompt(candidate_profile, cv_evaluation, question_evaluations)
    responses = []
    for attempt in range(2):
        raw = await client.complete(system, user if attempt == 0 else user + STRICT_JSON_SUFFIX)
        try:
            data = parse_json_response(raw)
            strengths = data.get("strengths", [])
            areas_for_growth = data.get("areas_for_growth", [])
            flags = data.get("flags", [])
            if not isinstance(strengths, list) or not isinstance(areas_for_growth, list) or not isinstance(flags, list):
                raise LLMParseError("Summary fields must be lists")
            return strengths, areas_for_growth, flags, True
        except LLMParseError:
            responses.append(raw)
            if attempt == 1:
                return [], [], ["[summary generation failed]"] , False

    return [], [], ["[summary generation failed]"] , False


def _build_summary_prompt(candidate_profile, cv_evaluation, question_evaluations):
    question_sections = []
    for q in question_evaluations:
        question_sections.append(
            f"Question ID: {q.question_id}\n"
            f"Question: {q.question_text}\n"
            f"Reference Answer: {q.reference_answer}\n"
            f"Candidate Answer: {q.candidate_answer}\n"
            f"Scores: {[(d.dimension_id, d.rating.name, d.justification) for d in q.dimension_scores]}\n"
        )
    questions_block = "\n".join(question_sections)

    cv_scores = [(d.dimension_id, d.rating.name, d.justification) for d in cv_evaluation.dimension_scores]

    return (
        f"Candidate Profile: {candidate_profile}\n\n"
        f"CV Scores: {cv_scores}\n\n"
        f"Question Evaluations:\n{questions_block}\n\n"
        f"Provide strengths, areas for growth, and flags based on the above."
    )
