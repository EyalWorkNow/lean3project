"""
TEVEL Verification Layer — Fact Verifier
==========================================
Cross-document fact verification using:
1. Lean proof status (if available)
2. Claim reconciliation across multiple sources
3. Evidence density scoring
4. Contradiction detection pipeline results

The FactVerifier is the gatekeeper between raw LLM extractions and
final trusted facts. Every claim must pass through this before being
eligible for the synthesis agent's answer.

Verification levels
-------------------
LEAN_PROVED    — Formal Lean 3 type-checker confirmed (strongest)
MULTI_SOURCE   — Appeared in ≥ 2 independent documents
SINGLE_SOURCE  — Appeared in only 1 document (weakest, flagged)
CONTRADICTED   — Contradicted by other claims (rejected)
LOW_CONFIDENCE — confidence < threshold (requires flagging)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from tevel_core.db.models import Claim, EvidencePointer


# ── Verification levels ───────────────────────────────────────────────────────

class VerificationLevel(str, Enum):
    LEAN_PROVED   = "lean_proved"
    MULTI_SOURCE  = "multi_source"
    SINGLE_SOURCE = "single_source"
    CONTRADICTED  = "contradicted"
    LOW_CONFIDENCE = "low_confidence"
    UNVERIFIED    = "unverified"

    @property
    def trust_score(self) -> float:
        return {
            "lean_proved":    1.0,
            "multi_source":   0.85,
            "single_source":  0.6,
            "contradicted":   0.0,
            "low_confidence": 0.4,
            "unverified":     0.3,
        }[self.value]

    @property
    def eligible_for_synthesis(self) -> bool:
        return self in {
            VerificationLevel.LEAN_PROVED,
            VerificationLevel.MULTI_SOURCE,
        }


# ── Results ───────────────────────────────────────────────────────────────────

@dataclass
class VerifiedClaim:
    """A claim decorated with a verification level and trust score."""
    claim: Claim
    level: VerificationLevel
    trust_score: float
    notes: list[str] = field(default_factory=list)
    source_doc_count: int = 1
    lean_proved: bool = False
    contradicted_by: list[str] = field(default_factory=list)  # claim_ids

    @property
    def eligible(self) -> bool:
        return self.level.eligible_for_synthesis

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim.claim_id,
            "statement": self.claim.statement,
            "polarity": self.claim.polarity,
            "confidence": self.claim.confidence,
            "trust_score": round(self.trust_score, 3),
            "level": self.level.value,
            "lean_proved": self.lean_proved,
            "source_doc_count": self.source_doc_count,
            "eligible_for_synthesis": self.eligible,
            "notes": self.notes,
        }


@dataclass
class VerificationReport:
    """Summary of a full verification pass."""
    total: int
    lean_proved: int = 0
    multi_source: int = 0
    single_source: int = 0
    contradicted: int = 0
    low_confidence: int = 0
    unverified: int = 0
    eligible_count: int = 0
    verified_claims: list[VerifiedClaim] = field(default_factory=list)

    @property
    def trust_rate(self) -> float:
        return round(self.eligible_count / max(self.total, 1), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "lean_proved": self.lean_proved,
            "multi_source": self.multi_source,
            "single_source": self.single_source,
            "contradicted": self.contradicted,
            "low_confidence": self.low_confidence,
            "unverified": self.unverified,
            "eligible_count": self.eligible_count,
            "trust_rate": self.trust_rate,
        }


# ── Fact Verifier ─────────────────────────────────────────────────────────────

class FactVerifier:
    """
    Classifies every claim into a VerificationLevel using
    Lean proof status, source count, confidence thresholds, and
    contradiction information.

    Parameters
    ----------
    lean_proved_ids : set[str]
        Claim IDs proved by the Lean verifier (no sorry).
    contradicted_ids : set[str]
        Claim IDs flagged as contradicted by ContradictionDetector.
    min_confidence : float
        Claims below this threshold are marked LOW_CONFIDENCE.
    multi_source_min_docs : int
        Minimum number of distinct doc_ids for a claim to be MULTI_SOURCE.
    """

    def __init__(
        self,
        lean_proved_ids: set[str] | None = None,
        contradicted_ids: set[str] | None = None,
        min_confidence: float = 0.7,
        multi_source_min_docs: int = 2,
    ) -> None:
        self.lean_proved_ids: set[str] = lean_proved_ids or set()
        self.contradicted_ids: set[str] = contradicted_ids or set()
        self.min_confidence = min_confidence
        self.multi_source_min_docs = multi_source_min_docs

    def verify(self, claims: Sequence[Claim]) -> VerificationReport:
        """
        Run verification on a list of claims.

        Returns a VerificationReport with per-claim VerifiedClaim objects.
        """
        report = VerificationReport(total=len(claims))

        for claim in claims:
            vc = self._verify_one(claim)
            report.verified_claims.append(vc)

            # Accumulate counts
            level = vc.level
            if level == VerificationLevel.LEAN_PROVED:
                report.lean_proved += 1
            elif level == VerificationLevel.MULTI_SOURCE:
                report.multi_source += 1
            elif level == VerificationLevel.SINGLE_SOURCE:
                report.single_source += 1
            elif level == VerificationLevel.CONTRADICTED:
                report.contradicted += 1
            elif level == VerificationLevel.LOW_CONFIDENCE:
                report.low_confidence += 1
            else:
                report.unverified += 1

            if vc.eligible:
                report.eligible_count += 1

        return report

    def _verify_one(self, claim: Claim) -> VerifiedClaim:
        notes: list[str] = []
        doc_ids = {e.doc_id for e in claim.evidence}
        lean_proved = claim.claim_id in self.lean_proved_ids
        contradicted = claim.claim_id in self.contradicted_ids

        # Priority: contradicted > lean_proved > multi_source > low_confidence
        if contradicted:
            return VerifiedClaim(
                claim=claim,
                level=VerificationLevel.CONTRADICTED,
                trust_score=0.0,
                notes=["Claim is contradicted by at least one other claim."],
                source_doc_count=len(doc_ids),
                lean_proved=False,
                contradicted_by=list(self.contradicted_ids),
            )

        if lean_proved:
            return VerifiedClaim(
                claim=claim,
                level=VerificationLevel.LEAN_PROVED,
                trust_score=1.0,
                notes=["Formally verified by Lean 3 type-checker."],
                source_doc_count=len(doc_ids),
                lean_proved=True,
            )

        if claim.confidence < self.min_confidence:
            notes.append(f"Confidence {claim.confidence:.2f} below threshold {self.min_confidence}.")
            return VerifiedClaim(
                claim=claim,
                level=VerificationLevel.LOW_CONFIDENCE,
                trust_score=claim.confidence * 0.6,
                notes=notes,
                source_doc_count=len(doc_ids),
            )

        if len(doc_ids) >= self.multi_source_min_docs:
            notes.append(f"Supported by {len(doc_ids)} distinct documents.")
            return VerifiedClaim(
                claim=claim,
                level=VerificationLevel.MULTI_SOURCE,
                trust_score=min(0.85 + 0.03 * (len(doc_ids) - 1), 0.97),
                notes=notes,
                source_doc_count=len(doc_ids),
            )

        if claim.evidence:
            notes.append("Supported by a single document source.")
            return VerifiedClaim(
                claim=claim,
                level=VerificationLevel.SINGLE_SOURCE,
                trust_score=claim.confidence * 0.7,
                notes=notes,
                source_doc_count=len(doc_ids),
            )

        return VerifiedClaim(
            claim=claim,
            level=VerificationLevel.UNVERIFIED,
            trust_score=0.3,
            notes=["No evidence pointers found."],
            source_doc_count=0,
        )

    def eligible_claims(self, claims: Sequence[Claim]) -> list[Claim]:
        """Return only claims that pass verification (eligible for synthesis)."""
        report = self.verify(claims)
        return [vc.claim for vc in report.verified_claims if vc.eligible]
