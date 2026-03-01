"""Query router — answer questions against indexed corpus."""
from __future__ import annotations
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from tevel_core.orchestration.pipelines import answer_query
from tevel_core.db.models import AnswerResponse

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    doc_ids: list[str] | None = None


@router.post("/ask", response_model=AnswerResponse, summary="Ask a question")
def ask(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")
    return answer_query(query=req.query, doc_ids=req.doc_ids)
