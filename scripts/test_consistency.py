#!/usr/bin/env python3
"""
LLM Consistency Testing Script

Runs multiple evaluation trials on the same candidate data to measure LLM response
consistency and detect drift. This is critical for production reliability and prompt
quality assessment.

Usage:
    python scripts/test_consistency.py [--trials N] [--max-variance V] [--session PATH]

Example:
    python scripts/test_consistency.py --trials 5 --max-variance 0.3
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from candidate_evaluator import compile_evaluation
from cv_evaluator import evaluate_cv, extract_profile
from cv_evaluator.models import CVDocument, JobDescription
from llm.client import LLMClient
from llm.prompt_loader import PromptLoader
from qa_evaluator import evaluate_question
from qa_evaluator.models import QuestionInput
from shared.config import load_config


async def run_single_trial(
    cv: CVDocument,
    jd: JobDescription,
    questions: list[QuestionInput],
    config,
    client: LLMClient,
    prompt_loader: PromptLoader,
    trial_num: int,
) -> dict[str, Any]:
    """Run a single evaluation trial and return key metrics."""
    print(f"  Trial {trial_num}...", end="", flush=True)
    
    candidate_profile = await extract_profile(cv, config, client, prompt_loader)
    cv_eval = await evaluate_cv(cv, jd, config, client, prompt_loader)
    qa_evals = [
        await evaluate_question(q, config, client, prompt_loader)
        for q in questions
    ]
    result = await compile_evaluation(
        candidate_profile, cv, jd, cv_eval, qa_evals, config, prompt_loader, client
    )
    
    print(f" ✓ (overall: {result.overall_score:.2f}, rec: {result.recommendation.value})")
    
    return {
        "trial": trial_num,
        "overall_score": result.overall_score,
        "cv_score": result.cv_score,
        "qa_score": result.qa_score,
        "recommendation": result.recommendation.value,
        "num_strengths": len(result.strengths),
        "num_areas_for_growth": len(result.areas_for_growth),
        "num_flags": len(result.flags),
    }


async def run_consistency_test(
    session_path: str,
    trials: int,
    max_variance: float,
) -> bool:
    """
    Run multiple trials and check consistency.
    
    Returns True if variance is within acceptable bounds, False otherwise.
    """
    print(f"\n{'='*70}")
    print(f"LLM CONSISTENCY TEST")
    print(f"{'='*70}")
    print(f"Session:      {session_path}")
    print(f"Trials:       {trials}")
    print(f"Max Variance: {max_variance}")
    print(f"{'='*70}\n")
    
    with open(session_path) as f:
        data = json.load(f)
    
    cv = CVDocument(content=data["cv"])
    jd = JobDescription(content=data["job_description"])
    questions = [
        QuestionInput(
            question_id=q["question_id"],
            question_text=q["question_text"],
            reference_answer=q["reference_answer"],
            candidate_answer=q["candidate_answer"],
        )
        for q in data["questions"]
    ]
    
    config_path = os.getenv("CONFIG_PATH", "configs/default.yaml")
    config = load_config(config_path)
    
    api_key = os.getenv("REPLICATE_API_KEY")
    if not api_key:
        print("ERROR: REPLICATE_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)
    
    client = LLMClient(config.llm, api_key)
    prompt_loader = PromptLoader("prompts")
    
    print("Running trials...")
    results = []
    for i in range(1, trials + 1):
        trial_result = await run_single_trial(
            cv, jd, questions, config, client, prompt_loader, i
        )
        results.append(trial_result)
    
    print(f"\n{'='*70}")
    print("CONSISTENCY ANALYSIS")
    print(f"{'='*70}\n")
    
    overall_scores = [r["overall_score"] for r in results]
    cv_scores = [r["cv_score"] for r in results]
    qa_scores = [r["qa_score"] for r in results]
    recommendations = [r["recommendation"] for r in results]
    
    mean_overall = mean(overall_scores)
    std_overall = stdev(overall_scores) if len(overall_scores) > 1 else 0.0
    variance_overall = std_overall / mean_overall if mean_overall > 0 else 0.0
    
    mean_cv = mean(cv_scores)
    std_cv = stdev(cv_scores) if len(cv_scores) > 1 else 0.0
    
    mean_qa = mean(qa_scores)
    std_qa = stdev(qa_scores) if len(qa_scores) > 1 else 0.0
    
    print(f"Overall Score:")
    print(f"  Mean:              {mean_overall:.3f}")
    print(f"  Std Dev:           {std_overall:.3f}")
    print(f"  Coefficient of Var: {variance_overall:.3f} (max: {max_variance})")
    print(f"  Range:             [{min(overall_scores):.2f}, {max(overall_scores):.2f}]")
    print()
    
    print(f"CV Score:")
    print(f"  Mean:              {mean_cv:.3f}")
    print(f"  Std Dev:           {std_cv:.3f}")
    print(f"  Range:             [{min(cv_scores):.2f}, {max(cv_scores):.2f}]")
    print()
    
    print(f"Q&A Score:")
    print(f"  Mean:              {mean_qa:.3f}")
    print(f"  Std Dev:           {std_qa:.3f}")
    print(f"  Range:             [{min(qa_scores):.2f}, {max(qa_scores):.2f}]")
    print()
    
    rec_counts = {}
    for rec in recommendations:
        rec_counts[rec] = rec_counts.get(rec, 0) + 1
    
    print(f"Recommendations:")
    for rec, count in sorted(rec_counts.items(), key=lambda x: -x[1]):
        pct = (count / trials) * 100
        print(f"  {rec:12s}: {count}/{trials} ({pct:.1f}%)")
    print()
    
    print(f"{'='*70}")
    if variance_overall <= max_variance:
        print(f"✓ PASS: Variance {variance_overall:.3f} is within acceptable bounds ({max_variance})")
        print(f"{'='*70}\n")
        return True
    else:
        print(f"✗ FAIL: Variance {variance_overall:.3f} exceeds threshold ({max_variance})")
        print(f"{'='*70}\n")
        print("RECOMMENDATION: Review prompts for ambiguity or tune LLM temperature settings.")
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test LLM consistency across multiple evaluation trials"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of trials to run (default: 3)",
    )
    parser.add_argument(
        "--max-variance",
        type=float,
        default=0.15,
        help="Maximum acceptable coefficient of variation (default: 0.15 = 15%%)",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="data/sample_session.json",
        help="Path to session JSON file (default: data/sample_session.json)",
    )
    
    args = parser.parse_args()
    
    success = asyncio.run(
        run_consistency_test(args.session, args.trials, args.max_variance)
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
