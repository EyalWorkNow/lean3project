"""Ollama adapter for tevel_core LLM client."""
from __future__ import annotations
import json
import urllib.error
import urllib.request

from tevel_core.config import settings
from tevel_core.llm.client import BaseLLMClient, LLMError


class OllamaClient(BaseLLMClient):
    def __init__(self):
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url.rstrip("/")
        self.timeout = settings.llm_timeout

    def _call_raw(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"num_ctx": 8192},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                envelope = json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise LLMError(f"Ollama unreachable at {self.base_url}: {e}") from e
        except json.JSONDecodeError as e:
            raise LLMError(f"Ollama returned non-JSON envelope: {e}") from e

        content = envelope.get("message", {}).get("content", "")
        if not content:
            raise LLMError(f"Ollama returned empty content. Keys: {list(envelope)}")
        return content
