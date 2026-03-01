"""
AnalystSynthesisAgent — writes final answers ONLY from EvidenceBundle.
Fail-closed: if bundle is empty it returns insufficient_data.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import EvidenceBundle, EvidencePointer
from tevel_core.llm.client import get_llm_client, LLMError
from tevel_core.config import settings


_SYSTEM = """You are TEVEL Analyst — a grounded, evidence-only research synthesist.
You MUST answer using ONLY the evidence passages provided.
Output ONLY valid JSON. No prose outside the JSON.
RULES (violating any = output insufficient_data):
1. Every claim in your answer must cite a specific [C#] chunk.
2. Never state something as fact if it is not in the evidence.
3. If the evidence is insufficient, set insufficient_data=true.
4. Report uncertainty honestly.
5. No textbook answers — use only what the evidence says."""

_SCHEMA = {
    "type": "object",
    "required": ["answer", "citations", "uncertainty", "insufficient_data"],
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["chunk_id", "doc_id", "snippet"],
                "properties": {
                    "chunk_id": {"type": "string"},
                    "doc_id": {"type": "string"},
                    "snippet": {"type": "string"},
                },
            },
        },
        "uncertainty": {"type": "string"},
        "insufficient_data": {"type": "boolean"},
        "insufficient_reason": {"type": "string"},
    },
}

_USER_TMPL = """QUERY: {query}

EVIDENCE CHUNKS:
{chunks_block}

KNOWN CLAIMS (pre-extracted):
{claims_block}

Instructions:
- Answer the query using ONLY the evidence above.
- Tag every claim as [C1], [C2], etc. corresponding to the chunk numbers above.
- If the evidence does not directly answer the query: set insufficient_data=true, explain in insufficient_reason.
- Return JSON only."""


class AnalystSynthesisAgent(AgentBase):
    name = "analyst"

    def __init__(self, db=None, llm=None):
        super().__init__(db, llm or get_llm_client())

    def run(self, bundle: EvidenceBundle) -> dict[str, Any]:  # type: ignore[override]
        if not bundle.top_chunks:
            return {
                "answer": "",
                "citations": [],
                "uncertainty": "No evidence retrieved.",
                "insufficient_data": True,
                "insufficient_reason": f"No chunks were retrieved for query: {bundle.query!r}. "
                                       "Upload relevant documents and try again.",
            }

        min_ev = settings.min_evidence_chunks
        if len(bundle.top_chunks) < min_ev:
            return {
                "answer": "",
                "citations": [],
                "uncertainty": "Insufficient evidence.",
                "insufficient_data": True,
                "insufficient_reason": f"Only {len(bundle.top_chunks)} chunk(s) retrieved; "
                                       f"minimum required: {min_ev}.",
            }

        # Build context blocks
        chunks_block = "\n\n".join(
            f"[C{i+1}] doc_id={c.doc_id} chunk_id={c.chunk_id} "
            f"(offset {c.start_offset}–{c.end_offset}):\n{c.text[:500]}"
            for i, c in enumerate(bundle.top_chunks)
        )
        claims_block = "\n".join(
            f"- [{cl.polarity}] {cl.statement}" for cl in bundle.top_claims[:10]
        ) or "(none)"

        user_prompt = _USER_TMPL.format(
            query=bundle.query,
            chunks_block=chunks_block,
            claims_block=claims_block,
        )

        try:
            resp = self.llm.generate_json(_SYSTEM, user_prompt, schema=_SCHEMA)
        except LLMError as e:
            return {
                "answer": "",
                "citations": [],
                "uncertainty": "LLM synthesis failed.",
                "insufficient_data": True,
                "insufficient_reason": f"LLM error: {e}",
            }

        # If model declared insufficient_data, honour it
        if resp.get("insufficient_data"):
            resp["answer"] = ""
        return resp
