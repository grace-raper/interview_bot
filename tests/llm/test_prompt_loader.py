import json
from pathlib import Path

import pytest

from llm.prompt_loader import PromptLoader


def _write_index(tmpdir: Path, mapping: dict) -> Path:
    index_path = tmpdir / "index.json"
    index_path.write_text(json.dumps(mapping), encoding="utf-8")
    return index_path


def test_active_version_and_load(tmp_path: Path):
    prompts_dir = tmp_path
    prompt_file = prompts_dir / "v1" / "cv_experience.md"
    prompt_file.parent.mkdir(parents=True)
    prompt_file.write_text("Return JSON", encoding="utf-8")

    _write_index(prompts_dir, {"active_version": "v1", "v1": {"cv_experience": "v1/cv_experience.md"}})

    loader = PromptLoader(str(prompts_dir))

    assert loader.active_version() == "v1"
    assert "Return JSON" in loader.load("cv_experience")


def test_load_raises_for_missing_version(tmp_path: Path):
    prompts_dir = tmp_path
    _write_index(prompts_dir, {"active_version": "v1", "v1": {}})

    loader = PromptLoader(str(prompts_dir))

    with pytest.raises(KeyError):
        loader.load("cv_experience", version="v2")


def test_load_raises_for_missing_key(tmp_path: Path):
    prompts_dir = tmp_path
    _write_index(prompts_dir, {"active_version": "v1", "v1": {}})

    loader = PromptLoader(str(prompts_dir))

    with pytest.raises(KeyError):
        loader.load("cv_experience")


def test_load_raises_for_missing_file(tmp_path: Path):
    prompts_dir = tmp_path
    _write_index(prompts_dir, {"active_version": "v1", "v1": {"cv_experience": "v1/cv_experience.md"}})

    loader = PromptLoader(str(prompts_dir))

    with pytest.raises(FileNotFoundError):
        loader.load("cv_experience")
