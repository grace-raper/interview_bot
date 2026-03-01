import json
from pathlib import Path
from typing import Optional


class PromptLoader:
    def __init__(self, prompts_dir: str, index_filename: str = "index.json"):
        self._dir = Path(prompts_dir)
        index_path = self._dir / index_filename
        with index_path.open(encoding="utf-8") as f:
            self._index = json.load(f)
        self._active_version = self._index["active_version"]

    def active_version(self) -> str:
        return self._active_version

    def load(self, key: str, version: Optional[str] = None) -> str:
        v = version or self._active_version
        if v not in self._index:
            raise KeyError(f"Prompt version {v!r} not in index.")
        version_map = self._index[v]
        if key not in version_map:
            raise KeyError(f"Prompt key {key!r} not found in version {v!r}.")
        rel_path = version_map[key]
        full_path = self._dir / rel_path
        return full_path.read_text(encoding="utf-8")
