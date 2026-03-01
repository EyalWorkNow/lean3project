"""Hybrid BM25 + vector retrieval with simple linear rerank."""
from __future__ import annotations
from typing import TYPE_CHECKING

from tevel_core.config import settings

if TYPE_CHECKING:
    from tevel_core.db.models import Chunk


class HybridRetriever:
    """Fuses BM25 and vector scores then reranks by linear combination."""

    def __init__(self, alpha: float = 0.5):
        """alpha: weight for vector score (1-alpha for BM25)."""
        self.alpha = alpha

    def retrieve(
        self,
        query: str,
        chunks: list["Chunk"],
        top_k: int | None = None,
    ) -> list[tuple["Chunk", float]]:
        from tevel_core.retrieval.bm25 import BM25Retriever
        from tevel_core.storage.vector_store import get_vector_store

        top_k = top_k or settings.top_k
        chunk_map = {c.chunk_id: c for c in chunks}
        if not chunk_map:
            return []

        # BM25
        bm25 = BM25Retriever()
        bm25.index(chunks)
        bm25_scores: dict[str, float] = dict(bm25.query(query, top_k=len(chunks)))

        # Vector
        vs = get_vector_store()
        vec_scores: dict[str, float] = dict(vs.query(query, top_k=len(chunks)))

        # Normalize to [0,1]
        def _norm(d: dict[str, float]) -> dict[str, float]:
            if not d:
                return {}
            mn, mx = min(d.values()), max(d.values())
            span = mx - mn or 1.0
            return {k: (v - mn) / span for k, v in d.items()}

        nb = _norm(bm25_scores)
        nv = _norm(vec_scores)

        all_ids = set(nb) | set(nv)
        fused: dict[str, float] = {
            cid: (1 - self.alpha) * nb.get(cid, 0.0) + self.alpha * nv.get(cid, 0.0)
            for cid in all_ids
            if cid in chunk_map
        }

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(chunk_map[cid], score) for cid, score in ranked]
