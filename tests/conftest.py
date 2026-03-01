import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from llm.client import LLMClient
from llm.prompt_loader import PromptLoader
from shared.config import load_config
from cv_evaluator.models import CVDocument, JobDescription


FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def mock_llm_responses():
    return json.loads((FIXTURES_DIR / "mock_llm_responses.json").read_text())


@pytest.fixture
def mock_client(mock_llm_responses):
    client = AsyncMock(spec=LLMClient)

    def side_effect(system_prompt, user_prompt):
        for key, response in mock_llm_responses.items():
            key_l = key.replace("_", " ")
            if key_l in system_prompt.lower() or key in system_prompt:
                return response
        return mock_llm_responses["qa_knowledge"]

    client.complete.side_effect = side_effect
    return client


@pytest.fixture(scope="session")
def default_config():
    return load_config("configs/default.yaml")


@pytest.fixture(scope="session")
def prompt_loader():
    return PromptLoader("prompts")


@pytest.fixture(scope="session")
def sample_cv():
    return CVDocument(content=(FIXTURES_DIR / "sample_cv.txt").read_text())


@pytest.fixture(scope="session")
def sample_jd():
    return JobDescription(content=(FIXTURES_DIR / "sample_jd.txt").read_text())