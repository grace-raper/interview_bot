import json
import os
import pytest
import httpx

from candidate_evaluator.compiler import compile_evaluation
from cv_evaluator.profile_extractor import extract_profile
from cv_evaluator.runner import evaluate_cv
from llm.client import LLMClient, LLMResponse
from llm.prompt_loader import PromptLoader
from qa_evaluator.runner import evaluate_all_questions
from shared.config import load_config
from candidate_evaluator.models import CandidateEvaluation
from shared.enums import Recommendation
from cv_evaluator.models import CVDocument, JobDescription
from qa_evaluator.models import QuestionInput


@pytest.mark.integration
@pytest.mark.asyncio
async def test_reachability():
    api_key = os.getenv("REPLICATE_API_KEY")
    if not api_key:
        pytest.skip("REPLICATE_API_KEY not set")

    cfg = load_config("configs/default.yaml")
    client = LLMClient(cfg.llm, api_key=api_key)
    resp = await client.complete("you are a test", "say hi")
    assert isinstance(resp, str)
    assert resp.strip()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_pipeline_smoke():
    api_key = os.getenv("REPLICATE_API_KEY")
    if not api_key:
        pytest.skip("REPLICATE_API_KEY not set")

    cfg = load_config("configs/default.yaml")
    prompt_loader = PromptLoader("prompts")
    client = LLMClient(cfg.llm, api_key=api_key)

    with open("data/sample_session.json", "r", encoding="utf-8") as f:
        session = json.load(f)

    cv = CVDocument(session["cv"])
    jd = JobDescription(session["job_description"])
    questions = [
        QuestionInput(
            question_id=q["question_id"],
            question_text=q["question_text"],
            reference_answer=q["reference_answer"],
            candidate_answer=q["candidate_answer"],
        )
        for q in session["questions"]
    ]

    profile = await extract_profile(cv, cfg, client, prompt_loader)
    cv_eval = await evaluate_cv(cv, jd, cfg, client, prompt_loader)
    q_evals = await evaluate_all_questions(questions, cfg, client, prompt_loader)
    result = await compile_evaluation(profile, cv, jd, cv_eval, q_evals, cfg, prompt_loader, client)

    assert isinstance(result, CandidateEvaluation)
    assert isinstance(result.recommendation, Recommendation)
    assert isinstance(result.overall_score, float)
    assert 1.0 <= result.overall_score <= 5.0
    assert len(result.question_evaluations) == 5
    assert result.is_complete_session is True
    assert isinstance(result.candidate_profile.name, str) and result.candidate_profile.name.strip()
    assert len(result.strengths) >= 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_retry_smoke(monkeypatch):
    cfg = load_config("configs/default.yaml")
    prompt_loader = PromptLoader("prompts")

    bad = {"output": "{"}
    good = {"output": json.dumps({
        "name": "Jane Doe",
        "current_job_title": "Senior Backend Engineer",
        "years_of_experience": 6,
        "skills": ["Go"],
        "resume_summary": "Backend engineer",
        "email": "",
        "phone": "",
    })}

    calls = {"count": 0}

    def handler(request: httpx.Request):
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(200, json=bad)
        return httpx.Response(200, json=good)

    transport = httpx.MockTransport(handler)
    client = LLMClient(cfg.llm, api_key="dummy", transport=transport)

    profile = await extract_profile(CVDocument("dummy"), cfg, client, prompt_loader)
    assert profile.name == "Jane Doe"
    assert calls["count"] == 2
