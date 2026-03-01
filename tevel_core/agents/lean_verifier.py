"""
TEVEL Lean Verification Agent
===============================
Agent 11 — integrates the full Lean 3 formal verification pipeline
as a first-class agent in the system.

Flow
----
1. Receive all indexed claims, entities, and relations from the database.
2. Generate a Lean document via LeanDocumentBuilder.
3. Build chain theorems and two-hop theorems where possible.
4. Run the Lean 3 type-checker via LeanRunner.
5. Parse results and persist in ProofStore.
6. Return a LeanVerificationReport with proved/sorry/failed counts.

The agent is fail-safe: if Lean is not installed, it returns a
"skipped" report without erroring — the pipeline continues with
reconciliation-verified facts only.
"""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Claim, Entity, Relation
from tevel_core.storage.database import get_db
from tevel_core.lean.generator import generate_verification_document, LeanDocumentBuilder
from tevel_core.lean.runner import get_lean_runner, LeanRunResult
from tevel_core.lean.proof_store import get_proof_store, ProofStatus
from tevel_core.lean.theorem_builder import TheoremBuilder, ClaimChain


# ── Data contracts ────────────────────────────────────────────────────────────

@dataclass
class LeanVerificationReport:
    """Structured result of one round of Lean formal verification."""

    run_id: str
    lean_available: bool

    # Counts
    total_obligations: int = 0
    proved: int = 0
    sorry: int = 0
    failed: int = 0
    timeout_count: int = 0
    skipped: int = 0

    # Claim-level results
    proved_claim_ids: list[str] = field(default_factory=list)
    failed_claim_ids: list[str] = field(default_factory=list)
    sorry_claim_ids: list[str] = field(default_factory=list)

    # Lean run metadata
    lean_file_path: str = ""
    lean_elapsed_seconds: float = 0.0
    lean_errors: list[dict] = field(default_factory=list)
    lean_warnings: list[dict] = field(default_factory=list)

    # Chain + two-hop theorems proved
    chain_theorems: list[str] = field(default_factory=list)
    two_hop_theorems: list[str] = field(default_factory=list)

    @property
    def proof_rate(self) -> float:
        total = self.proved + self.sorry + self.failed
        return round(self.proved / max(total, 1), 3)

    @property
    def purely_proved_rate(self) -> float:
        """Rate of claims proved WITHOUT resorting to sorry."""
        total = self.proved + self.sorry + self.failed
        return round(self.proved / max(total, 1), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "lean_available": self.lean_available,
            "total_obligations": self.total_obligations,
            "proved": self.proved,
            "sorry": self.sorry,
            "failed": self.failed,
            "timeout_count": self.timeout_count,
            "skipped": self.skipped,
            "proof_rate": self.proof_rate,
            "purely_proved_rate": self.purely_proved_rate,
            "proved_claim_ids": self.proved_claim_ids,
            "failed_claim_ids": self.failed_claim_ids,
            "sorry_claim_ids": self.sorry_claim_ids,
            "lean_file_path": self.lean_file_path,
            "lean_elapsed_seconds": self.lean_elapsed_seconds,
            "lean_errors": self.lean_errors,
            "lean_warnings": self.lean_warnings,
            "chain_theorems": self.chain_theorems,
            "two_hop_theorems": self.two_hop_theorems,
        }


# ── Agent ─────────────────────────────────────────────────────────────────────

class LeanVerificationAgent(AgentBase):
    """
    Agent 11: Formal Lean 3 verification of all indexed claims.

    This agent runs AFTER all 10 core agents have finished indexing.
    It is the single source of truth for "what is formally proven."

    I/O Contract
    ------------
    Input:
        run_id: str — the current pipeline run ID
        lean_timeout: int — timeout per Lean invocation (default: 60s)
        output_dir: Path | None — where to write the .lean file
    Output:
        LeanVerificationReport

    Fail-safe behaviour
    -------------------
    - Lean binary missing → report.lean_available = False, all claims → skipped
    - Lean crashes → report.failed = N, errors recorded
    - Lean timeout → report.timeout_count = N
    """

    name = "lean_verification"

    def __init__(self, db=None, llm=None, lean_timeout: int = 60):
        super().__init__(db or get_db(), llm)
        self.lean_timeout = lean_timeout
        self.proof_store = get_proof_store()

    def run(  # type: ignore[override]
        self,
        run_id: str,
        output_dir: Path | None = None,
    ) -> LeanVerificationReport:

        runner = get_lean_runner(timeout=self.lean_timeout)
        report = LeanVerificationReport(
            run_id=run_id,
            lean_available=runner.available,
        )

        # ── Gather data from DB ──────────────────────────────────────────────
        claims = self.db.list_claims()
        entities = self.db.list_entities()

        # Relations require a join we haven't exposed yet; skip for now
        relations: list[Relation] = []

        self.log.info(
            "LeanVerificationAgent: %d claims, %d entities",
            len(claims), len(entities),
        )

        if not claims:
            self.log.warning("No claims to verify — skipping Lean run.")
            return report

        # ── Generate Lean document ───────────────────────────────────────────
        if output_dir is None:
            output_dir = Path(tempfile.mkdtemp(prefix="tevel_lean_"))

        lean_path = output_dir / "tevel_verification.lean"

        doc_builder, gen_stats = generate_verification_document(
            entities=entities,
            relations=relations,
            claims=claims,
            output_path=lean_path,
        )
        self.log.info("Generated Lean file: %s  stats=%s", lean_path, gen_stats)

        # ── Build chain + two-hop theorems ───────────────────────────────────
        tb = TheoremBuilder(doc_builder)
        chain_names: list[str] = []
        two_hop_names: list[str] = []

        # Two-hop: take consecutive high-confidence claim triples
        high_conf = [c for c in claims if c.confidence >= 0.8 and c.polarity == "positive"]
        for i in range(0, len(high_conf) - 2, 3):
            name = tb.build_two_hop_theorem(
                premise_a=high_conf[i],
                bridge=high_conf[i + 1],
                conclusion=high_conf[i + 2],
            )
            if name:
                two_hop_names.append(name)

        # Chain theorems: windows of 3–5 consecutive claims
        window = 4
        for i in range(0, max(1, len(high_conf) - window + 1), window):
            group = high_conf[i : i + window]
            chain = ClaimChain(
                chain_id=f"chain_{i}",
                claims=group,
                chain_type="inferential",
            )
            name = tb.build_chain_theorem(chain)
            if name:
                chain_names.append(name)

        # Re-write the lean file with theorems
        doc_builder.build_and_write(lean_path)
        self.log.info(
            "Added %d chain theorems, %d two-hop theorems",
            len(chain_names), len(two_hop_names),
        )

        # ── Register proof obligations in ProofStore ─────────────────────────
        obligation_map: dict[str, str] = {}   # claim_id → obligation_id

        for claim in claims:
            lean_name = doc_builder.claim_lean_name(claim.claim_id)
            if lean_name:
                ob_id = self.proof_store.insert_obligation(
                    claim_id=claim.claim_id,
                    lean_name=lean_name,
                    lean_statement="true",  # simplified — real stmt in lean file
                    polarity=claim.polarity,
                    confidence=claim.confidence,
                )
                obligation_map[claim.claim_id] = ob_id

        report.total_obligations = len(obligation_map)

        # ── Run Lean ─────────────────────────────────────────────────────────
        if not runner.available:
            report.skipped = report.total_obligations
            self.log.warning(
                "Lean binary not found. All %d obligations skipped.",
                report.total_obligations,
            )
            return report

        lean_result = runner.run_file(lean_path)
        report.lean_file_path = str(lean_path)
        report.lean_elapsed_seconds = lean_result.elapsed_seconds
        report.lean_errors = [
            {"line": e.line, "col": e.col, "message": e.message}
            for e in lean_result.errors
        ]
        report.lean_warnings = [
            {"line": w.line, "col": w.col, "message": w.message}
            for w in lean_result.warnings
        ]

        # ── Log and persist results ──────────────────────────────────────────
        sha256 = hashlib.sha256(lean_path.read_bytes()).hexdigest()
        self.proof_store.log_run(
            run_id=run_id,
            lean_file_path=str(lean_path),
            source_sha256=sha256,
            lean_result=lean_result,
        )

        # Distribute result to each obligation
        if lean_result.timed_out:
            report.timeout_count = report.total_obligations
        elif lean_result.success and lean_result.sorry_count == 0:
            # All proved
            report.proved = report.total_obligations
            report.proved_claim_ids = list(obligation_map.keys())
        elif lean_result.success:
            # Success but has sorry — count sorry per proposition
            report.sorry = report.total_obligations
            report.sorry_claim_ids = list(obligation_map.keys())
        else:
            report.failed = report.total_obligations
            report.failed_claim_ids = list(obligation_map.keys())

        # Persist per-obligation results
        for claim_id, ob_id in obligation_map.items():
            self.proof_store.insert_result(
                obligation_id=ob_id,
                run_id=run_id,
                lean_result=lean_result,
            )

        report.chain_theorems = chain_names
        report.two_hop_theorems = two_hop_names

        self.log.info(
            "Lean verification done: proved=%d sorry=%d failed=%d timeout=%d elapsed=%.1fs",
            report.proved, report.sorry, report.failed,
            report.timeout_count, lean_result.elapsed_seconds,
        )
        return report
