"""
Three orchestration pipelines:
  A) ingest_and_index(source)
  B) answer_query(query)
  C) reindex(doc_id)
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.conductor import ConductorAgent
from tevel_core.agents.ingestion import IngestionAgent
from tevel_core.agents.normalization import NormalizationChunkingAgent
from tevel_core.agents.entity_extractor import EntitySchemaExtractorAgent
from tevel_core.agents.canonicalization import CanonicalizationDedupAgent
from tevel_core.agents.relation_builder import RelationEventBuilderAgent
from tevel_core.agents.claims_indexer import ClaimsEvidenceIndexerAgent
from tevel_core.agents.retrieval import RetrievalGroundingAgent
from tevel_core.agents.analyst import AnalystSynthesisAgent
from tevel_core.agents.verifier import QAVerifierAgent
from tevel_core.db.models import AnswerResponse, Run
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client


def _agents():
    db = get_db()
    llm = get_llm_client()
    return db, llm


# ── Pipeline A: Ingest & Index ────────────────────────────────────────────────

def ingest_and_index(source: str, source_type: str = "file", metadata: dict | None = None) -> dict[str, Any]:
    """
    Full ingestion pipeline:
    Ingest → Normalize/Chunk → EntityExtract → Canonicalize → Relations → Claims
    """
    db, llm = _agents()
    conductor = ConductorAgent(db=db)
    run = Run(mode="ingest")

    # State shared across steps
    state: dict[str, Any] = {}

    def step_ingest():
        result = IngestionAgent(db=db).run(source=source, source_type=source_type, metadata=metadata)
        if result["status"] == "duplicate":
            raise RuntimeError(f"Document already indexed (doc_id={result['doc_id']}). Use reindex to update.")
        state.update(result)
        return result

    def step_normalize():
        result = NormalizationChunkingAgent(db=db).run(
            doc_id=state["doc_id"], raw_text=state["raw_text"]
        )
        state["chunks"] = result["chunks"]
        return result

    def step_entities():
        return EntitySchemaExtractorAgent(db=db, llm=llm).run(chunks=state["chunks"])

    def step_canonicalize():
        return CanonicalizationDedupAgent(db=db, llm=llm).run()

    def step_relations():
        return RelationEventBuilderAgent(db=db, llm=llm).run(chunks=state["chunks"])

    def step_claims():
        return ClaimsEvidenceIndexerAgent(db=db, llm=llm).run(chunks=state["chunks"])

    return conductor.run_pipeline(
        mode="ingest",
        run=run,
        steps=[
            ("ingest", step_ingest),
            ("normalize_chunk", step_normalize),
            ("entity_extract", step_entities),
            ("canonicalize", step_canonicalize),
            ("relation_build", step_relations),
            ("claims_index", step_claims),
        ],
    )


# ── Pipeline B: Answer Query ──────────────────────────────────────────────────

def answer_query(query: str, doc_ids: list[str] | None = None) -> AnswerResponse:
    """
    Query pipeline: Retrieve → Synthesize → QA Verify → AnswerResponse
    """
    db, llm = _agents()
    conductor = ConductorAgent(db=db)
    run = Run(mode="query")
    state: dict[str, Any] = {}

    def step_retrieve():
        result = RetrievalGroundingAgent(db=db).run(query=query, doc_ids=doc_ids)
        state["bundle"] = result["bundle"]
        return result

    def step_synthesize():
        result = AnalystSynthesisAgent(db=db, llm=llm).run(bundle=state["bundle"])
        state["analyst"] = result
        return result

    def step_verify():
        result = QAVerifierAgent(db=db).run(analyst_output=state["analyst"], bundle=state["bundle"])
        state["verifier"] = result
        return result

    pipeline_result = conductor.run_pipeline(
        mode="query",
        run=run,
        steps=[
            ("retrieve", step_retrieve),
            ("synthesize", step_synthesize),
            ("verify", step_verify),
        ],
    )

    analyst = state.get("analyst", {})
    verifier = state.get("verifier", {})
    bundle = state.get("bundle")

    # Build citations from analyst output (validated by verifier)
    from tevel_core.db.models import EvidencePointer
    citations = [
        EvidencePointer(
            doc_id=c.get("doc_id", ""),
            chunk_id=c.get("chunk_id", ""),
            start_offset=0, end_offset=0,
            snippet=c.get("snippet", ""),
        )
        for c in analyst.get("citations", [])
    ]

    return AnswerResponse(
        run_id=pipeline_result["run_id"],
        query=query,
        answer=analyst.get("answer", ""),
        insufficient_data=analyst.get("insufficient_data", False),
        insufficient_reason=analyst.get("insufficient_reason", ""),
        citations=citations,
        uncertainty=analyst.get("uncertainty", ""),
        evidence_bundle_summary={
            "chunk_count": len(bundle.top_chunks) if bundle else 0,
            "claim_count": len(bundle.top_claims) if bundle else 0,
        },
        verifier_passed=verifier.get("passed", False),
        verifier_notes=verifier.get("notes", []),
    )


# ── Pipeline C: Reindex ───────────────────────────────────────────────────────

def reindex(doc_id: str) -> dict[str, Any]:
    """Idempotent reindex: re-chunk and re-extract for a given doc_id."""
    db, llm = _agents()
    conductor = ConductorAgent(db=db)
    run = Run(mode="reindex")
    state: dict[str, Any] = {}

    def step_get_text():
        from tevel_core.db.schema import CREATE_SQL
        with db._conn() as conn:
            row = conn.execute("SELECT normalized_text FROM document_text WHERE doc_id=?", (doc_id,)).fetchone()
        if not row:
            raise ValueError(f"No normalized text found for doc_id={doc_id!r}")
        state["text"] = row["normalized_text"]
        return {"doc_id": doc_id, "text_length": len(state["text"])}

    def step_rechunk():
        result = NormalizationChunkingAgent(db=db).run(doc_id=doc_id, raw_text=state["text"])
        state["chunks"] = result["chunks"]
        return result

    def step_entities():
        return EntitySchemaExtractorAgent(db=db, llm=llm).run(chunks=state["chunks"])

    def step_claims():
        return ClaimsEvidenceIndexerAgent(db=db, llm=llm).run(chunks=state["chunks"])

    return conductor.run_pipeline(
        mode="reindex",
        run=run,
        steps=[
            ("get_text", step_get_text),
            ("rechunk", step_rechunk),
            ("entity_extract", step_entities),
            ("claims_index", step_claims),
        ],
    )
