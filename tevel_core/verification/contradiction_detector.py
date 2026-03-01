"""
TEVEL Contradiction Detector
==============================
Hybrid LLM + rule-based contradiction detection with evidence tracking.

Detection strategies (applied in order)
----------------------------------------
1. Polarity flip: same subject, same object, opposite polarity claims
   e.g. "X increases Y" vs "X decreases Y"

2. Negation conflict: "A is B" vs "A is not B"
   Detected via simple negation patterns.

3. Numeric conflict: "A is 42%" vs "A is 17%"
   Heuristic: extract numbers from similar statements and flag if > 2x apart.

4. Temporal conflict: "A happened before B" vs "A happened after B"
   Requires time entity extraction.

5. LLM arbitration (optional): for ambiguous cases, query the LLM
   to confirm or dismiss a potential contradiction.

All confirmed contradictions are written to a ContradictionRecord
which includes evidence for BOTH sides.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from tevel_core.db.models import Claim, EvidencePointer


# ── Data contracts ────────────────────────────────────────────────────────────

@dataclass
class ContradictionRecord:
    """
    Represents a confirmed contradiction between two claims.
    Both claims have evidence — this is not a guess.
    """
    claim_a_id: str
    claim_b_id: str
    claim_a_statement: str
    claim_b_statement: str
    detection_method: str    # polarity_flip | negation | numeric | llm
    confidence: float        # 0.0–1.0 how sure we are this is a contradiction
    evidence_a: list[EvidencePointer] = field(default_factory=list)
    evidence_b: list[EvidencePointer] = field(default_factory=list)
    resolution: str = "unresolved"   # unresolved | a_wins | b_wins | coexists
    resolution_notes: str = ""

    def summary(self) -> str:
        return (
            f"CONTRADICTION [{self.detection_method}] "
            f'"{self.claim_a_statement[:60]}" ↔ "{self.claim_b_statement[:60]}" '
            f"(conf={self.confidence:.2f})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_a_id": self.claim_a_id,
            "claim_b_id": self.claim_b_id,
            "claim_a_statement": self.claim_a_statement,
            "claim_b_statement": self.claim_b_statement,
            "detection_method": self.detection_method,
            "confidence": round(self.confidence, 3),
            "resolution": self.resolution,
            "resolution_notes": self.resolution_notes,
        }


# ── Pattern sets ──────────────────────────────────────────────────────────────

_NEGATION_PATTERNS = [
    (re.compile(r"\bis\b"), re.compile(r"\bis\s+not\b|\bisn't\b")),
    (re.compile(r"\bhas\b"), re.compile(r"\bhas\s+not\b|\bhasn't\b|\bdoes\s+not\s+have\b")),
    (re.compile(r"\bincreases\b"), re.compile(r"\bdecreases\b|\bdoes\s+not\s+increase\b")),
    (re.compile(r"\bpromotes\b"), re.compile(r"\binhibits\b|\bsuppresses\b")),
    (re.compile(r"\bcauses\b"), re.compile(r"\bprevents\b|\bdoes\s+not\s+cause\b")),
    (re.compile(r"\bactivates\b"), re.compile(r"\bdeactivates\b|\binactivates\b")),
    (re.compile(r"\bassociated\s+with\b"), re.compile(r"\bnot\s+associated\s+with\b")),
    (re.compile(r"\bregulates\b"), re.compile(r"\bdoes\s+not\s+regulate\b")),
]

_NUMBER_RE = re.compile(r"\b(\d+\.?\d*)\s*(%|fold|x|times|mg|g|mL|μM|nM|mmol)?\b")


def _extract_numbers(text: str) -> list[float]:
    return [float(m.group(1)) for m in _NUMBER_RE.finditer(text)]


def _text_similarity(a: str, b: str) -> float:
    """
    Simple Jaccard token similarity.
    Returns 0.0 – 1.0. Used to find candidate contradicting pairs.
    """
    tokens_a = set(re.sub(r"[^a-z0-9]", " ", a.lower()).split())
    tokens_b = set(re.sub(r"[^a-z0-9]", " ", b.lower()).split())
    if not tokens_a or not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    intersection = len(tokens_a & tokens_b)
    return intersection / union


# ── Detector ──────────────────────────────────────────────────────────────────

class ContradictionDetector:
    """
    Detects contradictions between claims using rule-based heuristics
    and optionally LLM arbitration.

    Parameters
    ----------
    min_similarity : float
        Minimum Jaccard similarity for two claims to be compared.
        Keeps O(n²) comparisons tractable by skipping dissimilar claims.
    numeric_ratio_threshold : float
        If two numbers in similar statements differ by more than this ratio,
        flag as a numeric conflict.
    llm : optional LLM client for arbitration
    """

    def __init__(
        self,
        min_similarity: float = 0.35,
        numeric_ratio_threshold: float = 2.0,
        llm: Any = None,
    ) -> None:
        self.min_similarity = min_similarity
        self.numeric_ratio_threshold = numeric_ratio_threshold
        self.llm = llm

    def detect(self, claims: Sequence[Claim]) -> list[ContradictionRecord]:
        """
        Detect all contradictions in *claims*.
        Complexity: O(n²) comparisons — use page-level batching for large corpora.
        """
        records: list[ContradictionRecord] = []
        claim_list = list(claims)

        for i in range(len(claim_list)):
            for j in range(i + 1, len(claim_list)):
                a, b = claim_list[i], claim_list[j]
                rec = self._compare_pair(a, b)
                if rec:
                    records.append(rec)

        return records

    def _compare_pair(self, a: Claim, b: Claim) -> Optional[ContradictionRecord]:
        """
        Compare two claims for contradiction.
        Returns ContradictionRecord if contradiction found, else None.
        """
        sim = _text_similarity(a.statement, b.statement)
        if sim < self.min_similarity:
            return None

        # 1. Polarity flip
        if a.polarity != b.polarity and a.polarity != "uncertain" and b.polarity != "uncertain":
            return ContradictionRecord(
                claim_a_id=a.claim_id,
                claim_b_id=b.claim_id,
                claim_a_statement=a.statement,
                claim_b_statement=b.statement,
                detection_method="polarity_flip",
                confidence=round(sim * min(a.confidence, b.confidence), 3),
                evidence_a=list(a.evidence),
                evidence_b=list(b.evidence),
            )

        text_a = a.statement.lower()
        text_b = b.statement.lower()

        # 2. Negation conflict
        for pos_pat, neg_pat in _NEGATION_PATTERNS:
            if pos_pat.search(text_a) and neg_pat.search(text_b):
                return ContradictionRecord(
                    claim_a_id=a.claim_id,
                    claim_b_id=b.claim_id,
                    claim_a_statement=a.statement,
                    claim_b_statement=b.statement,
                    detection_method="negation",
                    confidence=round(sim * 0.85, 3),
                    evidence_a=list(a.evidence),
                    evidence_b=list(b.evidence),
                )
            # Check the reverse
            if pos_pat.search(text_b) and neg_pat.search(text_a):
                return ContradictionRecord(
                    claim_a_id=b.claim_id,
                    claim_b_id=a.claim_id,
                    claim_a_statement=b.statement,
                    claim_b_statement=a.statement,
                    detection_method="negation",
                    confidence=round(sim * 0.85, 3),
                    evidence_a=list(b.evidence),
                    evidence_b=list(a.evidence),
                )

        # 3. Numeric conflict
        nums_a, nums_b = _extract_numbers(text_a), _extract_numbers(text_b)
        if nums_a and nums_b and sim > 0.5:
            for n_a in nums_a:
                for n_b in nums_b:
                    if n_a == 0 or n_b == 0:
                        continue
                    ratio = max(n_a, n_b) / min(n_a, n_b)
                    if ratio > self.numeric_ratio_threshold:
                        return ContradictionRecord(
                            claim_a_id=a.claim_id,
                            claim_b_id=b.claim_id,
                            claim_a_statement=a.statement,
                            claim_b_statement=b.statement,
                            detection_method="numeric",
                            confidence=round(min(0.7, sim * 0.9), 3),
                            evidence_a=list(a.evidence),
                            evidence_b=list(b.evidence),
                            resolution_notes=f"Numeric discrepancy: {n_a} vs {n_b} (ratio={ratio:.1f}x)",
                        )

        return None

    def contradicted_claim_ids(self, claims: Sequence[Claim]) -> set[str]:
        """Return set of claim_ids involved in any contradiction."""
        records = self.detect(claims)
        ids: set[str] = set()
        for r in records:
            ids.add(r.claim_a_id)
            ids.add(r.claim_b_id)
        return ids
