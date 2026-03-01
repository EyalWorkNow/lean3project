"""
TEVEL Evidence Scorer
=======================
Heuristic scoring of evidence quality for chunks and citations.

Scores
------
recency_score     : newer text is generally more reliable (date extraction)
citation_density  : density of citations within the chunk text
specificity_score : specific claims (numbers, names) > vague claims
length_score      : longer chunks have more context (bounded)
field_score       : domain-specific keyword density

composite_score = weighted combination of the above (0.0 – 1.0)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

from tevel_core.db.models import Chunk


# ── Signal patterns ───────────────────────────────────────────────────────────

_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")
_CITATION_RE = re.compile(
    r"\((?:[A-Z][a-z]+\s+(?:et\s+al\.?\s+)?)?\d{4}\)"  # (Smith et al. 2023)
    r"|\[\d+\]"                                          # [42]
    r"|doi:\s*10\.\d+"                                   # doi:10.1234
)
_NUMBER_RE = re.compile(r"\b\d+\.?\d*\s*(?:%|fold|x|mg|g|mL|μM|nM|mmol|p\s*[<=>]\s*0\.\d+)\b")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")  # proper nouns

_DOMAIN_KEYWORDS = {
    "microbiome", "bacterium", "bacteria", "gut", "inflammation",
    "cytokine", "enzyme", "receptor", "gene", "protein", "pathway",
    "clinical", "trial", "study", "cohort", "participants", "patients",
    "significant", "p-value", "confidence", "interval",
}

CURRENT_YEAR = datetime.now().year


# ── Scoring ───────────────────────────────────────────────────────────────────

@dataclass
class EvidenceScoreResult:
    chunk_id: str
    recency: float
    citation_density: float
    specificity: float
    length: float
    domain_relevance: float
    composite: float
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "recency": round(self.recency, 3),
            "citation_density": round(self.citation_density, 3),
            "specificity": round(self.specificity, 3),
            "length": round(self.length, 3),
            "domain_relevance": round(self.domain_relevance, 3),
            "composite": round(self.composite, 3),
        }


class EvidenceScorer:
    """
    Scores the quality of evidence chunks on a 0–1 scale.

    Weights can be customized to domain needs.

    Default weights:
        recency          0.15
        citation_density 0.25
        specificity      0.30
        length           0.10
        domain_relevance 0.20
    """

    WEIGHTS = {
        "recency": 0.15,
        "citation_density": 0.25,
        "specificity": 0.30,
        "length": 0.10,
        "domain_relevance": 0.20,
    }

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self._w = {**self.WEIGHTS, **(weights or {})}
        total = sum(self._w.values())
        if abs(total - 1.0) > 0.01:
            # Normalize weights
            self._w = {k: v / total for k, v in self._w.items()}

    def score(self, chunk: Chunk) -> EvidenceScoreResult:
        text = chunk.text
        text_len = len(text)
        notes: list[str] = []

        # ── Recency ──────────────────────────────────────────────────────────
        years = [int(m.group(0)) for m in _YEAR_RE.finditer(text)]
        if years:
            most_recent = max(years)
            age = CURRENT_YEAR - most_recent
            recency = max(0.0, 1.0 - age * 0.05)  # lose 5% per year
            notes.append(f"year={most_recent} age={age} → recency={recency:.2f}")
        else:
            recency = 0.5
            notes.append("no year detected → recency=0.50")

        # ── Citation density ──────────────────────────────────────────────────
        citation_count = len(_CITATION_RE.findall(text))
        # 0 citations = 0.2, 1 = 0.5, 2 = 0.7, 3+ = 0.9+
        citation_density = 1.0 - math.exp(-0.5 * citation_count)
        notes.append(f"citations={citation_count} → density={citation_density:.2f}")

        # ── Specificity ───────────────────────────────────────────────────────
        numeric_count = len(_NUMBER_RE.findall(text))
        proper_noun_count = len(_ENTITY_RE.findall(text))
        # Normalise to per-1000-char
        norm = max(1, text_len / 1000)
        specificity = min(1.0, (numeric_count * 0.15 + proper_noun_count * 0.05) / norm)
        notes.append(f"numbers={numeric_count} proper_nouns={proper_noun_count} → spec={specificity:.2f}")

        # ── Length ────────────────────────────────────────────────────────────
        # Optimal: 300–800 chars
        if text_len < 50:
            length = 0.2
        elif text_len < 300:
            length = 0.5
        elif text_len <= 800:
            length = 1.0
        else:
            length = max(0.5, 1.0 - (text_len - 800) / 4000)
        notes.append(f"length={text_len} → {length:.2f}")

        # ── Domain relevance ──────────────────────────────────────────────────
        lower = text.lower()
        domain_hits = sum(1 for kw in _DOMAIN_KEYWORDS if kw in lower)
        domain_relevance = min(1.0, domain_hits / max(len(_DOMAIN_KEYWORDS) * 0.3, 1))
        notes.append(f"domain_hits={domain_hits} → relevance={domain_relevance:.2f}")

        # ── Composite ─────────────────────────────────────────────────────────
        composite = (
            self._w["recency"] * recency
            + self._w["citation_density"] * citation_density
            + self._w["specificity"] * specificity
            + self._w["length"] * length
            + self._w["domain_relevance"] * domain_relevance
        )

        return EvidenceScoreResult(
            chunk_id=chunk.chunk_id,
            recency=recency,
            citation_density=citation_density,
            specificity=specificity,
            length=length,
            domain_relevance=domain_relevance,
            composite=round(composite, 4),
            notes=notes,
        )

    def score_batch(self, chunks: list[Chunk]) -> list[EvidenceScoreResult]:
        """Score all chunks and return sorted by composite score (best first)."""
        results = [self.score(c) for c in chunks]
        results.sort(key=lambda r: r.composite, reverse=True)
        return results

    def top_chunks(self, chunks: list[Chunk], top_k: int = 10) -> list[Chunk]:
        """Return the top_k highest-scoring chunks."""
        if not chunks:
            return []
        scored = self.score_batch(chunks)
        top_ids = {r.chunk_id for r in scored[:top_k]}
        return [c for c in chunks if c.chunk_id in top_ids]
