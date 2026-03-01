"""
QAVerifierAgent — validates JSON output, checks evidence coverage, detects contradictions.
Can fail the answer (fail-closed).
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import EvidenceBundle
from tevel_core.storage.database import get_db
from tevel_core.config import settings


class QAVerifierAgent(AgentBase):
    name = "verifier"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm)

    def run(self, analyst_output: dict[str, Any], bundle: EvidenceBundle) -> dict[str, Any]:  # type: ignore[override]
        notes: list[str] = []
        passed = True

        # ── Rule 1: must have answer or explanation ───────────────────────────
        answer = analyst_output.get("answer", "")
        insufficient = analyst_output.get("insufficient_data", False)
        if not answer and not insufficient:
            notes.append("FAIL: answer is empty and insufficient_data is not set.")
            passed = False

        # ── Rule 2: citations must reference real chunk_ids ───────────────────
        valid_chunk_ids = {c.chunk_id for c in bundle.top_chunks}
        citations = analyst_output.get("citations", [])
        for cit in citations:
            cid = cit.get("chunk_id", "")
            if cid and cid not in valid_chunk_ids:
                notes.append(f"FAIL: citation references unknown chunk_id={cid!r}.")
                passed = False

        # ── Rule 3: evidence coverage — if answer is present, need >= 1 citation ──
        if answer and not insufficient:
            if not citations:
                notes.append("FAIL: answer provided but no citations given.")
                passed = False
            elif len(citations) < settings.min_evidence_chunks:
                notes.append(
                    f"WARN: only {len(citations)} citation(s); minimum recommended: {settings.min_evidence_chunks}."
                )

        # ── Rule 4: contradiction detection ──────────────────────────────────
        pos_claims = {c.statement for c in bundle.top_claims if c.polarity == "positive"}
        neg_claims = {c.statement for c in bundle.top_claims if c.polarity == "negative"}
        if pos_claims & neg_claims:
            contradicting = list(pos_claims & neg_claims)[:3]
            notes.append(f"WARN: contradicting claims detected: {contradicting}")

        # ── Rule 5: uncertainty field must be present if answer exists ────────
        if answer and not insufficient and not analyst_output.get("uncertainty"):
            notes.append("WARN: answer has no uncertainty statement.")

        # ── Final result ──────────────────────────────────────────────────────
        if not passed:
            self.log.warning("QA FAILED: %s", notes)
        else:
            self.log.info("QA passed. Notes: %s", notes)

        return {
            "passed": passed,
            "notes": notes,
            "citation_count": len(citations),
            "chunk_coverage": len(valid_chunk_ids),
        }
