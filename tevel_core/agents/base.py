"""Base class for all TEVEL agents."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any


class AgentBase:
    """Minimal base: logging, prompt loading, structured result."""

    name: str = "base"
    _PROMPT_DIR = Path(__file__).parent.parent / "prompts"

    def __init__(self, db: Any = None, llm: Any = None):
        self.db = db
        self.llm = llm
        self.log = logging.getLogger(f"tevel.{self.name}")

    def _load_prompt(self, filename: str) -> str:
        path = self._PROMPT_DIR / filename
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
        return ""

    def run(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError
