import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

# Make project modules importable when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from candidate_evaluator.compiler import compile_evaluation
from cv_evaluator.runner import evaluate_cv
from cv_evaluator.profile_extractor import extract_profile
from llm.client import LLMClient
from llm.response_parser import LLMParseError
from llm.prompt_loader import PromptLoader
from qa_evaluator.runner import evaluate_all_questions
from shared.config import load_config
from cv_evaluator.models import CVDocument, JobDescription, CandidateProfile
from qa_evaluator.models import QuestionInput


def _load_session(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid session JSON: {e}") from e


def _build_questions(raw_questions) -> list[QuestionInput]:
    questions = []
    for q in raw_questions:
        questions.append(
            QuestionInput(
                question_id=q["question_id"],
                question_text=q["question_text"],
                reference_answer=q["reference_answer"],
                candidate_answer=q["candidate_answer"],
            )
        )
    return questions


def _print_result(result):
    sep = "=" * 70
    sub = "-" * 70

    prof = result.candidate_profile
    skills_preview = ", ".join(prof.skills[:6]) + ("..." if len(prof.skills) > 6 else "")

    print(sep)
    print("CANDIDATE PROFILE")
    print(sep)
    print(f"Name:        {prof.name}")
    print(f"Title:       {prof.current_job_title}")
    print(f"Experience:  {prof.years_of_experience} years")
    print(f"Skills:      {skills_preview}")
    print(f"Summary:     {prof.resume_summary}")
    # print(f"Raw profile object: {prof}")
    print("\n" + sep)
    print("CV MATCH EVALUATION")
    print(sep + "\n")
    _print_table(
        headers=["Dimension", "Rating", "Justification"],
        rows=[(d.label, d.rating.name, _truncate(d.justification)) for d in result.cv_evaluation.dimension_scores],
        col_widths=(14, 12, 60),
    )
    print(sub)
    print(f"CV SCORE: {result.cv_score:.2f}/5")

    print("\n" + sep)
    print("Q&A EVALUATIONS")
    print(sep)
    for idx, qe in enumerate(result.question_evaluations, 1):
        print(f"\nQ{idx}: {qe.question_text}\n")
        _print_table(
            headers=["Dimension", "Rating", "Justification"],
            rows=[(d.label, d.rating.name, _truncate(d.justification)) for d in qe.dimension_scores],
            col_widths=(14, 12, 60),
            indent="  ",
        )
        print(f"\n Q{idx} SCORE: {qe.weighted_score:.2f}/5")
        print(sub)
    print(f"QA Weighted Score: {result.qa_score:.2f}/5")

    print("\n" + sep)
    print("EVALUATION SUMMARY")
    print(sep)
    print(f"Overall Score:   {result.overall_score:.2f}/5")
    print(f"Recommendation:  {result.recommendation.value}")
    print("\nStrengths:")
    for s in result.strengths:
        print(f" - {s}")
    print("\nAreas for Growth:")
    for a in result.areas_for_growth:
        print(f" - {a}")


def _print_table(headers, rows, col_widths=(15, 12, 50), indent=""):
    h_line = indent + " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    sep_line = indent + "-+-".join("-" * w for w in col_widths)
    print(h_line)
    print(sep_line)
    for row in rows:
        print(indent + " | ".join(str(cell).ljust(w) for cell, w in zip(row, col_widths)))


def _truncate(text: str, max_len: int = 60) -> str:
    t = str(text)
    return t if len(t) <= max_len else t[: max_len - 3] + "..."


def _to_dict(result):
    def dim_dict(d):
        return {
            "id": d.dimension_id,
            "label": d.label,
            "rating": d.rating.value,
            "justification": d.justification,
            "weight": d.weight,
            "all_valid": d.all_valid,
        }

    def qa_dict(q):
        return {
            "question_id": q.question_id,
            "question_text": q.question_text,
            "reference_answer": q.reference_answer,
            "candidate_answer": q.candidate_answer,
            "dimension_scores": [dim_dict(d) for d in q.dimension_scores],
            "weighted_score": q.weighted_score,
            "all_valid": q.all_valid,
        }

    return {
        "candidate_profile": {
            "name": result.candidate_profile.name,
            "current_job_title": result.candidate_profile.current_job_title,
            "years_of_experience": result.candidate_profile.years_of_experience,
            "skills": result.candidate_profile.skills,
            "resume_summary": result.candidate_profile.resume_summary,
            "email": result.candidate_profile.email,
            "phone": result.candidate_profile.phone,
        },
        "cv": result.cv.content,
        "job_description": result.job_description.content,
        "cv_evaluation": {
            "dimension_scores": [dim_dict(d) for d in result.cv_evaluation.dimension_scores],
            "weighted_score": result.cv_evaluation.weighted_score,
            "all_valid": result.cv_evaluation.all_valid,
            "evaluated_at": result.cv_evaluation.evaluated_at,
        },
        "question_evaluations": [qa_dict(q) for q in result.question_evaluations],
        "cv_score": result.cv_score,
        "qa_score": result.qa_score,
        "overall_score": result.overall_score,
        "recommendation": result.recommendation.value,
        "strengths": result.strengths,
        "areas_for_growth": result.areas_for_growth,
        "flags": result.flags,
        "is_complete_session": result.is_complete_session,
        "all_valid": result.all_valid,
        "prompt_version": result.prompt_version,
        "config_profile_name": result.config_profile_name,
        "evaluated_at": result.evaluated_at,
    }


def _write_json(result) -> str:
    data = _to_dict(result)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
    with open(tmp.name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return tmp.name


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate an interview session JSON")
    parser.add_argument("session_path", type=Path, help="Path to session JSON file")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Path to config YAML")
    parser.add_argument("--debug-profile", action="store_true", help="Print raw LLM profile responses")
    return parser.parse_args()


async def _load_candidate_profile(cv: CVDocument, config, client, prompt_loader, debug: bool = False) -> CandidateProfile:
    try:
        return await extract_profile(cv, config, client, prompt_loader, debug_profile=debug)
    except Exception as exc:
        print(f"[profile fallback] extract_profile failed: {exc}", file=sys.stderr)
        # Fallback to minimal profile if extraction fails
        return CandidateProfile(
            name="Candidate",
            current_job_title="",
            years_of_experience=0.0,
            skills=[],
            resume_summary=cv.content[:200],
        )


async def main_async(args):
    session = _load_session(args.session_path)
    config = load_config(str(args.config))
    prompt_loader = PromptLoader("prompts")

    api_key = os.getenv("REPLICATE_API_KEY")
    if not api_key:
        raise RuntimeError("REPLICATE_API_KEY env var is required")
    client = LLMClient(config.llm, api_key=api_key)

    cv = CVDocument(session["cv"])
    jd = JobDescription(session["job_description"])
    questions = _build_questions(session.get("questions", []))

    candidate_profile = await _load_candidate_profile(cv, config, client, prompt_loader, debug=args.debug_profile)
    cv_eval = await evaluate_cv(cv, jd, config, client, prompt_loader)
    q_evals = await evaluate_all_questions(questions, config, client, prompt_loader)
    result = await compile_evaluation(candidate_profile, cv, jd, cv_eval, q_evals, config, prompt_loader, client)

    _print_result(result)
    json_path = _write_json(result)
    print(f"\nFull JSON written to: {json_path}")


def main():
    args = parse_args()
    try:
        asyncio.run(main_async(args))
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except LLMParseError as e:
        print(f"LLM parse error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
