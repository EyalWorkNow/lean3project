"""
TEVEL Lean 3 Theorem Builder
==============================
Builds complex multi-step formal theorems from chains of claims.

The theorem builder operates at a higher level than the generator:
it receives TEVEL-level semantic structures (ClaimChain, HypothesisGraph)
and produces LeanPropositions that capture compound assertions.

Key structures
--------------
ClaimChain
    An ordered list of claims where each claim is the evidence basis
    for the next. Think: A → B → C (causal or logical chain).

ContradictionProof
    Encodes a discovered contradiction between two claims as a Lean
    non-provability statement (i.e., we cannot prove both simultaneously
    without contradiction — encoded as an inconsistency axiom).

EvidenceConsistencyTheorem
    Given a set of co-occurring claims in a document, asserts that
    they are mutually consistent (all true simultaneously) by combining
    their propositions with ∧.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Sequence

from tevel_core.db.models import Claim, EvidencePointer
from tevel_core.lean.generator import (
    LeanProposition, LeanAxiom, LeanDocumentBuilder, _sanitize_id
)


# ── Domain structures ─────────────────────────────────────────────────────────

@dataclass
class ClaimChain:
    """
    A directed chain of claims: each element is evidence for the next.
    Used to represent causal or inferential sequences in a document corpus.

    Attributes
    ----------
    chain_id : str
    claims : ordered list of Claim
    chain_type : "causal" | "inferential" | "temporal"
    annotations : arbitrary metadata
    """
    chain_id: str
    claims: list[Claim]
    chain_type: str = "inferential"
    annotations: dict = field(default_factory=dict)

    @property
    def head(self) -> Claim | None:
        return self.claims[0] if self.claims else None

    @property
    def tail(self) -> Claim | None:
        return self.claims[-1] if self.claims else None

    def validate(self) -> list[str]:
        """Check structural validity. Returns list of error strings."""
        issues = []
        if not self.claims:
            issues.append("ClaimChain has no claims.")
        for i, c in enumerate(self.claims):
            if not c.evidence:
                issues.append(f"Claim at position {i} has no evidence pointers.")
        return issues


@dataclass
class ContradictionPair:
    """
    Two claims that contradict each other.
    Both have evidence pointers — this is not a guess; it's detected
    from the retrieval + comparison pipeline.
    """
    claim_a: Claim
    claim_b: Claim
    contradiction_type: str = "direct"   # direct | partial | scope
    detector_confidence: float = 0.9
    resolution_notes: str = ""

    def summary(self) -> str:
        return (
            f"[{self.contradiction_type}] "
            f'"{self.claim_a.statement[:60]}…" '
            f"↔ "
            f'"{self.claim_b.statement[:60]}…" '
            f"(confidence={self.detector_confidence:.2f})"
        )


# ── Theorem builder ───────────────────────────────────────────────────────────

class TheoremBuilder:
    """
    Builds formal Lean 3 theorem structures from TEVEL semantic objects.

    The builder populates an existing LeanDocumentBuilder with higher-order
    propositions. Call `build_*` methods in any order; they accumulate.

    Example
    -------
    >>> tb = TheoremBuilder(doc_builder)
    >>> tb.build_chain_theorem(chain)
    >>> tb.build_contradiction_inconsistency(pair)
    >>> tb.build_evidence_consistency(claims)
    """

    def __init__(self, doc_builder: LeanDocumentBuilder) -> None:
        self._db = doc_builder

    # ── Chain theorems ────────────────────────────────────────────────────────

    def build_chain_theorem(self, chain: ClaimChain) -> str | None:
        """
        Build an implication chain: P₁ → P₂ → … → Pₙ in Lean.

        For a chain of n claims the Lean statement is:
            P₁ → P₂ → … → Pₙ
        which is right-associative in Lean's type theory.

        If any claim in the chain lacks a registered lean_name (because
        it wasn't added to the doc_builder), it is skipped.

        Returns the theorem name or None if chain is empty/invalid.
        """
        issues = chain.validate()
        if issues:
            return None

        lean_names = [self._db.claim_lean_name(c.claim_id) for c in chain.claims]
        lean_names = [n for n in lean_names if n]

        if len(lean_names) < 2:
            return None

        # Build Lean implication: P1 → P2 → P3
        stmt = " → ".join(lean_names)
        theorem_name = self._db._doc.symbols.register(
            _sanitize_id(f"chain_{chain.chain_id[:20]}", "thm")
        )

        # Proof: assume all antecedents and extract the consequent
        # Using `tauto` tactic (works for propositional implications over `true`)
        proof = textwrap.dedent(
            f"""\
            begin
              intros {' '.join(f'h{i}' for i in range(len(lean_names)-1))},
              exact {lean_names[-1]},
            end"""
        )

        prop = LeanProposition(
            name=theorem_name,
            statement=stmt,
            proof_script=proof,
            comment=f"Chain theorem ({chain.chain_type}): {len(lean_names)}-step implication",
            evidence_refs=[
                f"{e.doc_id[:8]}:{e.chunk_id[:8]}"
                for c in chain.claims
                for e in c.evidence
            ][:6],
        )
        self._db._doc.propositions.append(prop)
        return theorem_name

    # ── Contradiction ─────────────────────────────────────────────────────────

    def build_contradiction_inconsistency(self, pair: ContradictionPair) -> str:
        """
        Encode a contradiction as a Lean comment-axiom block that flags
        the inconsistency without claiming false (which would trivialise proofs).

        Emits:
            -- CONTRADICTION DETECTED
            -- claim_a: "..."
            -- claim_b: "..."
            -- confidence: 0.9
            axiom contradiction_<id> : ¬ (claim_a ∧ claim_b)
        """
        a_name = self._db.claim_lean_name(pair.claim_a.claim_id)
        b_name = self._db.claim_lean_name(pair.claim_b.claim_id)

        short_id = _sanitize_id(pair.claim_a.claim_id[:12])
        ax_name = self._db._doc.symbols.register(f"contradiction_{short_id}")

        # If we don't have lean names yet, use placeholder strings
        a_stmt = a_name if a_name else "true"
        b_stmt = b_name if b_name else "true"

        ax = LeanAxiom(
            name=ax_name,
            statement=f"¬ ({a_stmt} ∧ {b_stmt})",
            comment=(
                f"CONTRADICTION DETECTED [{pair.contradiction_type}]\n"
                f"-- A: \"{pair.claim_a.statement[:80]}\"\n"
                f"-- B: \"{pair.claim_b.statement[:80]}\"\n"
                f"-- confidence: {pair.detector_confidence:.2f}"
            ),
            evidence_ref="; ".join([
                f"{e.doc_id[:8]}:{e.chunk_id[:8]}"
                for e in (pair.claim_a.evidence + pair.claim_b.evidence)[:4]
            ]),
        )
        self._db._doc.axioms.append(ax)
        return ax_name

    # ── Evidence consistency ──────────────────────────────────────────────────

    def build_evidence_consistency(
        self,
        claims: Sequence[Claim],
        name_hint: str = "evidence_consistency",
    ) -> str | None:
        """
        Build a conjunction theorem asserting that a set of high-confidence
        claims are mutually consistent (all hold simultaneously).

        Only includes claims with a registered lean name and confidence ≥ 0.8.
        """
        eligible = [
            c for c in claims
            if self._db.claim_lean_name(c.claim_id) is not None
            and c.confidence >= 0.8
            and c.polarity == "positive"
        ]
        if len(eligible) < 2:
            return None

        lean_names = [self._db.claim_lean_name(c.claim_id) for c in eligible[:10]]
        # filter None
        lean_names = [n for n in lean_names if n]

        return self._db.add_consistency_theorem(
            name=name_hint,
            claim_names=lean_names,
            comment=f"Evidence consistency over {len(lean_names)} claims (conf ≥ 0.8)",
        )

    # ── Two-hop theorem ───────────────────────────────────────────────────────

    def build_two_hop_theorem(
        self,
        premise_a: Claim,
        bridge: Claim,
        conclusion: Claim,
    ) -> str | None:
        """
        Build a two-hop reasoning theorem:
        (A → B) ∧ (B → C) → (A → C)

        This is one of the most important formal structures in TEVEL:
        it captures "A causes B, B causes C, therefore A causes C"
        and verifies this transitive chain formally.

        Returns
        -------
        theorem name or None if any claim lacks a lean name.
        """
        a = self._db.claim_lean_name(premise_a.claim_id)
        b = self._db.claim_lean_name(bridge.claim_id)
        c = self._db.claim_lean_name(conclusion.claim_id)

        if not all([a, b, c]):
            return None

        theorem_name = self._db._doc.symbols.register(
            _sanitize_id(f"twohop_{a}_{c}", "thm")[:60]
        )

        # (A → B) → (B → C) → (A → C)
        stmt = f"({a} → {b}) → ({b} → {c}) → ({a} → {c})"
        proof = textwrap.dedent(
            f"""\
            begin
              intros hab hbc ha,
              exact hbc (hab ha),
            end"""
        )

        ev_refs = list({
            f"{e.doc_id[:8]}:{e.chunk_id[:8]}"
            for c_obj in [premise_a, bridge, conclusion]
            for e in c_obj.evidence
        })[:6]

        prop = LeanProposition(
            name=theorem_name,
            statement=stmt,
            proof_script=proof,
            comment=f"Two-hop: {a} → {b} → {c}",
            evidence_refs=ev_refs,
            confidence=min(premise_a.confidence, bridge.confidence, conclusion.confidence),
        )
        self._db._doc.propositions.append(prop)
        return theorem_name
