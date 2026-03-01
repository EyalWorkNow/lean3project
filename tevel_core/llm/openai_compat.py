"""OpenAI-compatible adapter (local endpoints like llama.cpp server)."""
from __future__ import annotations
import json
import urllib.error
import urllib.request

from tevel_core.config import settings
from tevel_core.llm.client import BaseLLMClient, LLMError


class OpenAICompatClient(BaseLLMClient):
    def __init__(self):
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url.rstrip("/")
        self.timeout = settings.llm_timeout

    def _call_raw(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer local",  # ignored by most local servers
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                envelope = json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise LLMError(f"LLM endpoint unreachable at {self.base_url}: {e}") from e

        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected OpenAI-compat response shape: {e}") from e

        if not content:
            raise LLMError("LLM returned empty content.")
        return content
