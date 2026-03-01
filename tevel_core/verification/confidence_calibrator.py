"""
TEVEL Confidence Calibrator
==============================
Calibrates raw LLM-reported confidence scores based on:
1. Evidence density (more evidence → more reliable)
2. Source quality indicators (study type, citation count)
3. Cross-document agreement rate
4. Model uncertainty signals

Calibration model
-----------------
calibrated = raw_confidence × density_factor × agreement_factor × quality_factor

Each factor is bounded in [0, 1] and computed from available metadata.
The calibrator never increases raw_confidence by more than 20%
(conservative: underpromise, overdeliver).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from tevel_core.db.models import Claim


# ── Quality signals ───────────────────────────────────────────────────────────

# Study type quality multipliers (based on evidence hierarchy)
_STUDY_QUALITY: dict[str, float] = {
    "meta_analysis": 1.0,
    "systematic_review": 0.95,
    "rct": 0.90,                    # randomised controlled trial
    "longitudinal": 0.85,
    "cohort": 0.80,
    "case_control": 0.75,
    "cross_sectional": 0.70,
    "case_series": 0.65,
    "case_report": 0.55,
    "expert_opinion": 0.50,
    "unknown": 0.60,
}


def _study_quality_score(metadata: dict[str, Any]) -> float:
    study_type = metadata.get("study_type", "unknown").lower().replace(" ", "_")
    return _STUDY_QUALITY.get(study_type, 0.60)


# ── Calibrator ────────────────────────────────────────────────────────────────

@dataclass
class CalibrationResult:
    claim_id: str
    raw_confidence: float
    calibrated_confidence: float
    density_factor: float
    agreement_factor: float
    quality_factor: float
    notes: list[str]

    @property
    def delta(self) -> float:
        return round(self.calibrated_confidence - self.raw_confidence, 4)


class ConfidenceCalibrator:
    """
    Adjusts raw LLM confidence scores using domain-specific signals.

    Parameters
    ----------
    max_boost : float
        Maximum multiplicative boost above raw confidence (default: 1.2).
    min_floor : float
        Absolute minimum calibrated confidence (default: 0.1).
    """

    def __init__(self, max_boost: float = 1.2, min_floor: float = 0.1) -> None:
        self.max_boost = max_boost
        self.min_floor = min_floor

    def calibrate(
        self,
        claim: Claim,
        doc_metadata: dict[str, Any] | None = None,
        all_claims: list[Claim] | None = None,
    ) -> CalibrationResult:
        """
        Calibrate a single claim's confidence.

        Parameters
        ----------
        claim : Claim
        doc_metadata : metadata dict from the document (study_type, citation_count, etc.)
        all_claims : all claims in the corpus — used for cross-claim agreement
        """
        meta = doc_metadata or {}
        notes: list[str] = []

        # ── Factor 1: Evidence density ─────────────────────────────────────
        ev_count = len(claim.evidence)
        density_factor = min(1.0, 0.5 + 0.1 * ev_count)
        notes.append(f"density_factor={density_factor:.2f} ({ev_count} evidence ptrs)")

        # ── Factor 2: Cross-document agreement ─────────────────────────────
        if all_claims:
            supporting = sum(
                1 for c in all_claims
                if c.claim_id != claim.claim_id
                and c.polarity == claim.polarity
                and _text_overlap(c.statement, claim.statement) > 0.4
            )
            agreement_factor = min(1.0, 0.6 + 0.1 * supporting)
            notes.append(f"agreement_factor={agreement_factor:.2f} ({supporting} similar claims)")
        else:
            agreement_factor = 0.7
            notes.append("agreement_factor=0.70 (no corpus comparison)")

        # ── Factor 3: Source quality ───────────────────────────────────────
        quality_factor = _study_quality_score(meta)
        citation_count = meta.get("citation_count", 0)
        if citation_count > 0:
            quality_factor = min(1.0, quality_factor + 0.01 * math.log1p(citation_count))
        notes.append(f"quality_factor={quality_factor:.2f} (study_type={meta.get('study_type', 'unknown')})")

        # ── Factor 4: Polarity penalty ─────────────────────────────────────
        polarity_factor = {"positive": 1.0, "negative": 0.9, "uncertain": 0.75}.get(
            claim.polarity, 0.8
        )

        # ── Compose ───────────────────────────────────────────────────────
        composite = density_factor * agreement_factor * quality_factor * polarity_factor
        # Apply as a modifier: cap boost at max_boost
        calibrated = claim.confidence * min(composite, self.max_boost)
        # Floor
        calibrated = max(self.min_floor, min(1.0, calibrated))

        return CalibrationResult(
            claim_id=claim.claim_id,
            raw_confidence=claim.confidence,
            calibrated_confidence=round(calibrated, 4),
            density_factor=round(density_factor, 4),
            agreement_factor=round(agreement_factor, 4),
            quality_factor=round(quality_factor, 4),
            notes=notes,
        )

    def calibrate_batch(
        self,
        claims: Sequence[Claim],
        doc_metadata_map: dict[str, Any] | None = None,
    ) -> list[CalibrationResult]:
        """Calibrate all claims in a batch. Returns calibration results in input order."""
        all_c = list(claims)
        results = []
        for claim in all_c:
            meta = (doc_metadata_map or {}).get(claim.claim_id, {})
            results.append(self.calibrate(claim, doc_metadata=meta, all_claims=all_c))
        return results

    def apply_to_claims(
        self, claims: list[Claim], doc_metadata_map: dict[str, Any] | None = None
    ) -> list[Claim]:
        """Return new Claim objects with calibrated confidence in-place."""
        results = self.calibrate_batch(claims, doc_metadata_map)
        calibrated_map = {r.claim_id: r.calibrated_confidence for r in results}
        updated = []
        for c in claims:
            if c.claim_id in calibrated_map:
                # Create a shallow copy with updated confidence
                updated.append(c.model_copy(update={"confidence": calibrated_map[c.claim_id]}))
            else:
                updated.append(c)
        return updated


def _text_overlap(a: str, b: str) -> float:
    """Token-level Jaccard similarity (fast, no deps)."""
    import re
    ta = set(re.sub(r"[^a-z0-9]", " ", a.lower()).split())
    tb = set(re.sub(r"[^a-z0-9]", " ", b.lower()).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
