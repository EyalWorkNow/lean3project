"""LLM client abstraction: generate_json with schema validation + retry."""
from __future__ import annotations
import json
import re
from typing import Any

import jsonschema  # type: ignore

from tevel_core.config import settings


class LLMError(Exception):
    """Raised when LLM fails after all retries."""


class SchemaValidationError(LLMError):
    """JSON output doesn't match the expected schema."""


def _extract_json(raw: str) -> dict[str, Any]:
    """Try to extract a JSON object from raw text."""
    # Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Find first {...} block
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise LLMError(f"Cannot extract JSON from LLM response. First 300 chars: {raw[:300]}")


def _validate(data: dict[str, Any], schema: dict[str, Any] | None) -> None:
    if schema:
        try:
            jsonschema.validate(data, schema)
        except jsonschema.ValidationError as e:
            raise SchemaValidationError(str(e.message)[:300]) from e


class BaseLLMClient:
    """Override _call_raw in subclasses."""

    def _call_raw(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        last_err: Exception | None = None

        for attempt in range(settings.llm_max_retries + 1):
            if attempt > 0:
                # Fix-JSON retry prompt
                fix_prompt = (
                    f"The previous JSON output was invalid.\n"
                    f"Error: {last_err}\n"
                    f"Schema: {json.dumps(schema, indent=2) if schema else 'none'}\n"
                    f"Original user request: {user_prompt}\n"
                    f"Output ONLY valid JSON matching the schema. No prose, no markdown."
                )
                user_prompt = fix_prompt

            try:
                raw = self._call_raw(system_prompt, user_prompt)
                data = _extract_json(raw)
                _validate(data, schema)
                return data
            except (LLMError, SchemaValidationError) as e:
                last_err = e
            except Exception as e:
                last_err = LLMError(str(e))

        raise last_err  # type: ignore[misc]


def get_llm_client() -> BaseLLMClient:
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        from tevel_core.llm.ollama import OllamaClient
        return OllamaClient()
    elif provider in ("openai_compat", "openai"):
        from tevel_core.llm.openai_compat import OpenAICompatClient
        return OpenAICompatClient()
    raise LLMError(f"Unknown LLM provider: {provider!r}. Set TEVEL_LLM_PROVIDER=ollama or openai_compat.")
