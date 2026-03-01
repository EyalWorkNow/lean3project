"""Status router — corpus stats and run history."""
from __future__ import annotations
from fastapi import APIRouter
from pydantic import BaseModel

from tevel_core.storage.database import get_db
from tevel_core.storage.vector_store import get_vector_store

router = APIRouter()


class StatusResponse(BaseModel):
    document_count: int
    chunk_count: int
    entity_count: int
    claim_count: int
    vector_store_count: int
    llm_provider: str
    recent_runs: list[dict]


@router.get("/", response_model=StatusResponse, summary="System status")
def status():
    from tevel_core.config import settings
    db = get_db()
    docs = db.list_documents()
    total_chunks = sum(len(db.get_chunks_for_doc(d.doc_id)) for d in docs)
    return StatusResponse(
        document_count=len(docs),
        chunk_count=total_chunks,
        entity_count=len(db.list_entities()),
        claim_count=len(db.list_claims()),
        vector_store_count=get_vector_store().count(),
        llm_provider=f"{settings.llm_provider}/{settings.llm_model}",
        recent_runs=db.list_runs(limit=5),
    )


@router.get("/documents", summary="List ingested documents")
def list_documents():
    db = get_db()
    return [{"doc_id": d.doc_id, "source_ref": d.source_ref,
             "source_type": d.source_type, "created_at": d.created_at} for d in db.list_documents()]


@router.get("/runs/{run_id}", summary="Get run trace")
def get_run(run_id: str):
    run = get_db().get_run(run_id)
    if not run:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return run.model_dump()
