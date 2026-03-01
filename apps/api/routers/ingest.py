"""Ingest router — upload files or raw text."""
from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from pydantic import BaseModel

from tevel_core.orchestration.pipelines import ingest_and_index

router = APIRouter()


class IngestTextRequest(BaseModel):
    text: str
    source_ref: str = "<inline>"
    metadata: dict = {}


class IngestResponse(BaseModel):
    run_id: str
    doc_id: str
    status: str
    chunk_count: int = 0
    trace_summary: dict = {}


@router.post("/file", response_model=IngestResponse, summary="Ingest a file (txt/pdf)")
async def ingest_file(file: Annotated[UploadFile, File()]):
    suffix = Path(file.filename or "doc.txt").suffix.lower() or ".txt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = ingest_and_index(
            source=tmp_path,
            source_type="file",
            metadata={"original_filename": file.filename},
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_errors=True)

    return IngestResponse(
        run_id=result["run_id"],
        doc_id=result["result"].get("doc_id", "") if isinstance(result.get("result"), dict) else "",
        status=result["status"],
        chunk_count=result.get("trace", {}).get("normalize_chunk", {}).get("summary", {}).get("chunk_count", 0),
        trace_summary={k: v.get("status") for k, v in result.get("trace", {}).items()},
    )


@router.post("/text", response_model=IngestResponse, summary="Ingest raw text")
async def ingest_text(req: IngestTextRequest):
    try:
        result = ingest_and_index(
            source=req.text,
            source_type="text",
            metadata={"source_ref": req.source_ref, **req.metadata},
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return IngestResponse(
        run_id=result["run_id"],
        doc_id=result.get("result", {}).get("doc_id", "") if isinstance(result.get("result"), dict) else "",
        status=result["status"],
        trace_summary={k: v.get("status") for k, v in result.get("trace", {}).items()},
    )
