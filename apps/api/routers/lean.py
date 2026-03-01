"""Lean 3 API router — proof status, theorem retrieval, on-demand verification."""
from __future__ import annotations
from pathlib import Path
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

from tevel_core.lean.proof_store import get_proof_store
from tevel_core.lean.runner import get_lean_runner

router = APIRouter()


class LeanVerifyRequest(BaseModel):
    run_id: str | None = None
    lean_timeout: int = 60


class LeanVerifyResponse(BaseModel):
    run_id: str
    lean_available: bool
    total_obligations: int = 0
    proved: int = 0
    sorry: int = 0
    failed: int = 0
    proof_rate: float = 0.0
    chain_theorems: list[str] = []
    two_hop_theorems: list[str] = []


@router.post("/verify", response_model=LeanVerifyResponse, summary="Run Lean 3 formal verification")
def run_lean_verify(req: LeanVerifyRequest):
    """Trigger Lean 3 type-checking on all indexed claims."""
    from tevel_core.agents.lean_verifier import LeanVerificationAgent
    import uuid
    run_id = req.run_id or str(uuid.uuid4())
    agent = LeanVerificationAgent(lean_timeout=req.lean_timeout)
    report = agent.run(run_id=run_id)
    return LeanVerifyResponse(
        run_id=run_id,
        lean_available=report.lean_available,
        total_obligations=report.total_obligations,
        proved=report.proved,
        sorry=report.sorry,
        failed=report.failed,
        proof_rate=report.proof_rate,
        chain_theorems=report.chain_theorems,
        two_hop_theorems=report.two_hop_theorems,
    )


@router.get("/proof-store/summary", summary="Proof store statistics")
def proof_store_summary():
    """Return aggregate proof statistics."""
    return get_proof_store().summary()


@router.get("/proof-store/obligations", summary="List all proof obligations")
def list_obligations(claim_id: str | None = None):
    """List proof obligations, optionally filtered by claim_id."""
    return get_proof_store().list_obligations(claim_id=claim_id)


@router.get("/proof-store/obligations/{obligation_id}", summary="Get proof obligation")
def get_obligation(obligation_id: str):
    """Get a specific proof obligation by ID."""
    ob = get_proof_store().get_obligation(obligation_id)
    if not ob:
        raise HTTPException(status_code=404, detail=f"Obligation {obligation_id!r} not found")
    return ob


@router.get("/proof-store/obligations/{obligation_id}/result", summary="Get latest proof result")
def get_obligation_result(obligation_id: str):
    """Get the most recent verification result for an obligation."""
    result = get_proof_store().get_latest_result(obligation_id)
    if not result:
        raise HTTPException(status_code=404, detail="No results found for this obligation.")
    return result


@router.get("/available", summary="Check if Lean 3 is available")
def lean_available():
    """Check whether the Lean 3 binary is discoverable on this machine."""
    runner = get_lean_runner()
    return {"available": runner.available, "binary": runner._binary}
