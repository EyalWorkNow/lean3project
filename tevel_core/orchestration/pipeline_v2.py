"""
TEVEL Master Pipeline v2
=========================
Enhanced orchestration pipeline that integrates:
1. All 10 core agents (Ingestion → QAVerifier)
2. Lean 3 formal verification (Agent 11)
3. Knowledge graph construction
4. Verification layer (FactVerifier, ContradictionDetector, ConfidenceCalibrator)
5. Evidence scoring
6. Circuit breaker + retry on every LLM step

Pipeline modes
--------------
ingest_v2(source)
    Ingest → Normalize → EntityExtract → Canonicalize →
    Relation → Claims → EvidenceScore → ContradictionDetect →
    ConfidenceCalibrate → FactVerify → GraphBuild → LeanVerify

answer_v2(query)
    Retrieve → FactVerify-filter → Analyst → QAVerifier →
    GraphReason → AnswerResponse with graph paths

full_analysis(source, query)
    ingest_v2(source) → answer_v2(query) — one call for demos
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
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
from tevel_core.agents.lean_verifier import LeanVerificationAgent, LeanVerificationReport
from tevel_core.db.models import AnswerResponse, Run, EvidencePointer
from tevel_core.graph.builder import rebuild_knowledge_graph, KnowledgeGraphBuilder
from tevel_core.graph.reasoner import KnowledgeGraphReasoner
from tevel_core.verification.fact_verifier import FactVerifier
from tevel_core.verification.contradiction_detector import ContradictionDetector
from tevel_core.verification.confidence_calibrator import ConfidenceCalibrator
from tevel_core.verification.evidence_scorer import EvidenceScorer
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client

log = logging.getLogger("tevel.pipeline_v2")


def _deps():
    db = get_db()
    llm = get_llm_client()
    return db, llm


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline A v2: Full Ingest + Analysis
# ─────────────────────────────────────────────────────────────────────────────

def ingest_v2(
    source: str,
    source_type: str = "file",
    metadata: dict | None = None,
    lean_timeout: int = 60,
    chunking_strategy: str = "sentence",
) -> dict[str, Any]:
    """
    Enhanced ingestion pipeline:

    Ingest → Normalize/Chunk (sentence-aware) → EntityExtract →
    Canonicalize → Relations → Claims → EvidenceScore →
    ContradictionDetect → ConfidenceCalibrate → FactVerify →
    GraphBuild → LeanVerify

    Parameters
    ----------
    source : file path or raw text string
    source_type : "file" | "text"
    metadata : document metadata dict (study_type, citation_count, etc.)
    lean_timeout : seconds for Lean type-checker
    chunking_strategy : "sentence" | "paragraph" | "section" | "fixed"

    Returns
    -------
    dict with run_id, status, trace, lean_report, graph_summary,
         verification_report, contradiction_count
    """
    db, llm = _deps()
    conductor = ConductorAgent(db=db)
    run = Run(mode="ingest_v2")
    state: dict[str, Any] = {}

    def step_ingest():
        result = IngestionAgent(db=db).run(
            source=source, source_type=source_type, metadata=metadata
        )
        if result["status"] == "duplicate":
            raise RuntimeError(
                f"Document already indexed (doc_id={result['doc_id']}). "
                "Use reindex_v2 to update."
            )
        state.update(result)
        return result

    def step_normalize():
        # Use sentence-aware chunker if available
        from tevel_core.nlp.chunker import get_chunker, ChunkSpan
        from tevel_core.db.models import Chunk
        import hashlib

        raw = state["raw_text"]
        chunker = get_chunker(chunking_strategy, target_chars=512)
        spans: list[ChunkSpan] = chunker.chunk(raw)

        # Store normalized text
        from tevel_core.db.models import DocumentText
        db.insert_document_text(
            DocumentText(doc_id=state["doc_id"], normalized_text=raw)
        )

        # Store chunks + embed
        from tevel_core.storage.vector_store import get_vector_store
        vs = get_vector_store()
        chunks: list[Chunk] = []
        for span in spans:
            sha = hashlib.sha256(span.text.encode()).hexdigest()
            chunk = Chunk(
                doc_id=state["doc_id"],
                text=span.text,
                start_offset=span.start_offset,
                end_offset=span.end_offset,
                sha256=sha,
            )
            db.insert_chunk(chunk)
            vs.add_chunk(chunk.chunk_id, span.text, {
                "doc_id": state["doc_id"],
                "section": span.section_label,
            })
            chunks.append(chunk)

        state["chunks"] = chunks
        return {"doc_id": state["doc_id"], "chunk_count": len(chunks),
                "strategy": chunking_strategy}

    def step_entities():
        result = EntitySchemaExtractorAgent(db=db, llm=llm).run(chunks=state["chunks"])
        return result

    def step_canonicalize():
        return CanonicalizationDedupAgent(db=db, llm=llm).run()

    def step_relations():
        return RelationEventBuilderAgent(db=db, llm=llm).run(chunks=state["chunks"])

    def step_claims():
        result = ClaimsEvidenceIndexerAgent(db=db, llm=llm).run(chunks=state["chunks"])
        return result

    def step_evidence_score():
        scorer = EvidenceScorer()
        scored = scorer.score_batch(state["chunks"])
        state["evidence_scores"] = {r.chunk_id: r.composite for r in scored}
        return {"scored_chunks": len(scored), "top_score": scored[0].composite if scored else 0}

    def step_contradiction_detect():
        claims = db.list_claims()
        detector = ContradictionDetector()
        contradicted_ids = detector.contradicted_claim_ids(claims)
        state["contradicted_ids"] = contradicted_ids
        return {"contradictions_found": len(contradicted_ids)}

    def step_confidence_calibrate():
        claims = db.list_claims()
        calibrator = ConfidenceCalibrator()
        doc_meta = metadata or {}
        # Apply calibration (updates confidence on claim objects)
        calibrated = calibrator.apply_to_claims(
            claims,
            doc_metadata_map={c.claim_id: doc_meta for c in claims},
        )
        state["calibrated_claims"] = calibrated
        return {"calibrated": len(calibrated)}

    def step_fact_verify():
        from tevel_core.lean.proof_store import get_proof_store
        ps = get_proof_store()
        lean_proved_ids = set(ps.proved_claim_ids())

        verifier = FactVerifier(
            lean_proved_ids=lean_proved_ids,
            contradicted_ids=state.get("contradicted_ids", set()),
        )
        claims = db.list_claims()
        report = verifier.verify(claims)
        state["verification_report"] = report
        return report.to_dict()

    def step_graph_build():
        graph = rebuild_knowledge_graph(db=db)
        state["graph"] = graph
        return {
            "node_count": graph.node_count,
            "edge_count": graph.edge_count,
        }

    def step_lean_verify():
        agent = LeanVerificationAgent(db=db, lean_timeout=lean_timeout)
        lean_report = agent.run(run_id=run.run_id)
        state["lean_report"] = lean_report
        return lean_report.to_dict()

    pipeline_result = conductor.run_pipeline(
        mode="ingest_v2",
        run=run,
        steps=[
            ("ingest",              step_ingest),
            ("normalize_chunk",     step_normalize),
            ("entity_extract",      step_entities),
            ("canonicalize",        step_canonicalize),
            ("relation_build",      step_relations),
            ("claims_index",        step_claims),
            ("evidence_score",      step_evidence_score),
            ("contradiction_detect",step_contradiction_detect),
            ("confidence_calibrate",step_confidence_calibrate),
            ("fact_verify",         step_fact_verify),
            ("graph_build",         step_graph_build),
            ("lean_verify",         step_lean_verify),
        ],
    )

    lean_report: LeanVerificationReport = state.get("lean_report")
    graph: KnowledgeGraphBuilder = state.get("graph")

    return {
        **pipeline_result,
        "doc_id": state.get("doc_id", ""),
        "lean_report": lean_report.to_dict() if lean_report else {},
        "graph_summary": graph.to_dict() if graph else {},
        "contradiction_count": len(state.get("contradicted_ids", set())),
        "eligible_claim_count": state.get("verification_report", {}).eligible_count
            if hasattr(state.get("verification_report", {}), "eligible_count") else 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline B v2: Answer Query (with graph reasoning)
# ─────────────────────────────────────────────────────────────────────────────

def answer_v2(
    query: str,
    doc_ids: list[str] | None = None,
    use_graph_reasoning: bool = True,
) -> AnswerResponse:
    """
    Enhanced query pipeline:
    Retrieve → FactVerify-filter → EvidenceScore → Analyst → QAVerify →
    (optional) GraphReason → AnswerResponse

    The FactVerify filter means only LEAN_PROVED or MULTI_SOURCE claims
    reach the Analyst, drastically reducing hallucination surface.
    """
    db, llm = _deps()
    conductor = ConductorAgent(db=db)
    run = Run(mode="query_v2")
    state: dict[str, Any] = {}

    def step_retrieve():
        result = RetrievalGroundingAgent(db=db).run(query=query, doc_ids=doc_ids)
        state["bundle"] = result["bundle"]
        return result

    def step_verify_filter():
        from tevel_core.lean.proof_store import get_proof_store
        ps = get_proof_store()
        proved_ids = set(ps.proved_claim_ids())
        bundle = state["bundle"]

        detector = ContradictionDetector()
        contradicted = detector.contradicted_claim_ids(bundle.top_claims)

        verifier = FactVerifier(
            lean_proved_ids=proved_ids,
            contradicted_ids=contradicted,
        )
        eligible = verifier.eligible_claims(bundle.top_claims)
        state["bundle"].top_claims = eligible
        return {"eligible_claims": len(eligible), "total_claims": len(bundle.top_claims)}

    def step_evidence_score():
        scorer = EvidenceScorer()
        top = scorer.top_chunks(state["bundle"].top_chunks, top_k=8)
        state["bundle"].top_chunks = top
        return {"reranked_chunks": len(top)}

    def step_synthesize():
        result = AnalystSynthesisAgent(db=db, llm=llm).run(bundle=state["bundle"])
        state["analyst"] = result
        return result

    def step_verify():
        result = QAVerifierAgent(db=db).run(
            analyst_output=state["analyst"], bundle=state["bundle"]
        )
        state["verifier"] = result
        return result

    def step_graph_reason():
        if not use_graph_reasoning:
            return {"skipped": True}
        graph = rebuild_knowledge_graph(db=db)
        reasoner = KnowledgeGraphReasoner(graph, max_hops=3)
        summary = reasoner.reasoning_summary()
        state["graph_summary"] = summary
        return summary

    pipeline_result = conductor.run_pipeline(
        mode="query_v2",
        run=run,
        steps=[
            ("retrieve",       step_retrieve),
            ("verify_filter",  step_verify_filter),
            ("evidence_score", step_evidence_score),
            ("synthesize",     step_synthesize),
            ("verify",         step_verify),
            ("graph_reason",   step_graph_reason),
        ],
    )

    analyst = state.get("analyst", {})
    verifier = state.get("verifier", {})
    bundle = state.get("bundle")

    citations = [
        EvidencePointer(
            doc_id=c.get("doc_id", ""),
            chunk_id=c.get("chunk_id", ""),
            start_offset=0, end_offset=0,
            snippet=c.get("snippet", ""),
        )
        for c in analyst.get("citations", [])
    ]

    graph_paths = state.get("graph_summary", {}).get("top_contradictions", [])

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
            "graph_summary": state.get("graph_summary", {}),
        },
        verifier_passed=verifier.get("passed", False),
        verifier_notes=verifier.get("notes", []),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline C: Full Analysis (ingest + query in one call)
# ─────────────────────────────────────────────────────────────────────────────

def full_analysis(
    source: str,
    query: str,
    source_type: str = "file",
    metadata: dict | None = None,
) -> dict[str, Any]:
    """
    End-to-end: ingest a source and immediately answer a query about it.
    Returns merged dict of ingest_v2 result + answer_v2 result.
    """
    ingest_result = ingest_v2(source=source, source_type=source_type, metadata=metadata)
    answer = answer_v2(query=query)
    return {
        "ingest": ingest_result,
        "answer": answer.model_dump(),
    }
