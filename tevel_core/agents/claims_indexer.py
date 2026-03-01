"""
ClaimsEvidenceIndexerAgent — produces verifiable claims with mandatory evidence pointers.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Claim, EvidencePointer, Chunk
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client, LLMError


_SYSTEM = """You are a scientific claim extraction engine.
Extract specific, testable claims from the text.
Output ONLY valid JSON. No prose.
Every claim MUST cite evidence (doc_id, chunk_id, offsets, snippet).
Do NOT make claims that are not directly supported by the text.
If the text contains no clear claims, return an empty list."""

_SCHEMA = {
    "type": "object",
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["statement", "polarity", "confidence", "evidence"],
                "properties": {
                    "statement": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["positive", "negative", "uncertain"]},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "evidence": {
                        "type": "object",
                        "required": ["doc_id", "chunk_id", "start_offset", "end_offset", "snippet"],
                        "properties": {
                            "doc_id": {"type": "string"},
                            "chunk_id": {"type": "string"},
                            "start_offset": {"type": "integer"},
                            "end_offset": {"type": "integer"},
                            "snippet": {"type": "string"},
                        },
                    },
                },
            },
        }
    },
}

_USER_TMPL = """doc_id: {doc_id}
chunk_id: {chunk_id}
chunk_start_offset: {chunk_start}

TEXT:
\"\"\"
{text}
\"\"\"

Extract factual claims. For each claim:
- statement: a self-contained declarative sentence
- polarity: positive (asserted), negative (negated), or uncertain
- confidence: your confidence 0.0–1.0
- evidence: doc_id, chunk_id, character offsets (relative to chunk start), and snippet

Return JSON only."""


class ClaimsEvidenceIndexerAgent(AgentBase):
    name = "claims_indexer"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm or get_llm_client())

    def run(self, chunks: list[Chunk]) -> dict[str, Any]:  # type: ignore[override]
        total_claims = 0

        for chunk in chunks:
            user_prompt = _USER_TMPL.format(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                chunk_start=chunk.start_offset,
                text=chunk.text[:2000],
            )
            try:
                resp = self.llm.generate_json(_SYSTEM, user_prompt, schema=_SCHEMA)
            except LLMError as e:
                self.log.warning("Claims LLM failed chunk=%s: %s", chunk.chunk_id, e)
                continue

            for item in resp.get("claims", []):
                try:
                    ev_raw = item.get("evidence", {})
                    evidence = EvidencePointer(
                        doc_id=ev_raw.get("doc_id", chunk.doc_id),
                        chunk_id=ev_raw.get("chunk_id", chunk.chunk_id),
                        start_offset=chunk.start_offset + ev_raw.get("start_offset", 0),
                        end_offset=chunk.start_offset + ev_raw.get("end_offset", 0),
                        snippet=ev_raw.get("snippet", ""),
                    )
                    claim = Claim(
                        statement=item["statement"],
                        polarity=item.get("polarity", "positive"),
                        evidence=[evidence],
                        confidence=float(item.get("confidence", 1.0)),
                    )
                    self.db.insert_claim(claim)
                    total_claims += 1
                except Exception as exc:
                    self.log.warning("Bad claim item: %s", exc)

        self.log.info("Indexed %d claims", total_claims)
        return {"claims_indexed": total_claims}
