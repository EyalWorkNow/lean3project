"""
RetrievalGroundingAgent — hybrid BM25+vector retrieval, outputs EvidenceBundle.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import EvidenceBundle, EvidencePointer, Chunk
from tevel_core.retrieval.hybrid import HybridRetriever
from tevel_core.storage.database import get_db
from tevel_core.config import settings


class RetrievalGroundingAgent(AgentBase):
    name = "retrieval"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm)

    def run(self, query: str, doc_ids: list[str] | None = None) -> dict[str, Any]:  # type: ignore[override]
        # Gather all chunks (optionally filtered by doc_ids)
        if doc_ids:
            chunks = []
            for did in doc_ids:
                chunks.extend(self.db.get_chunks_for_doc(did))
        else:
            docs = self.db.list_documents()
            chunks: list[Chunk] = []
            for doc in docs:
                chunks.extend(self.db.get_chunks_for_doc(doc.doc_id))

        if not chunks:
            self.log.warning("No chunks found for retrieval.")
            bundle = EvidenceBundle(query=query)
            return {"bundle": bundle, "chunk_count": 0}

        retriever = HybridRetriever(alpha=0.5)
        ranked = retriever.retrieve(query, chunks, top_k=settings.top_k)

        top_chunks = [chunk for chunk, _ in ranked]
        score_map = {chunk.chunk_id: score for chunk, score in ranked}

        # Build citations
        citations: list[EvidencePointer] = []
        for chunk in top_chunks:
            citations.append(EvidencePointer(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                snippet=chunk.text[:200],
            ))

        # Relevant entities (those with mentions in top chunks)
        top_chunk_ids = {c.chunk_id for c in top_chunks}
        all_entities = self.db.list_entities()
        # Top claims
        all_claims = self.db.list_claims()
        relevant_claims = [
            c for c in all_claims
            if any(e.chunk_id in top_chunk_ids for e in c.evidence)
        ][:10]

        bundle = EvidenceBundle(
            query=query,
            top_chunks=top_chunks,
            top_entities=all_entities[:20],
            top_claims=relevant_claims,
            citations=citations,
            retrieval_scores=score_map,
        )

        self.log.info("Retrieved %d chunks for query=%r", len(top_chunks), query[:60])
        return {"bundle": bundle, "chunk_count": len(chunks), "retrieved": len(top_chunks)}
