"""BM25 retrieval over stored chunks."""
from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tevel_core.db.models import Chunk


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._corpus: list[str] = []
        self._ids: list[str] = []
        self._bm25: object | None = None

    def index(self, chunks: list["Chunk"]) -> None:
        from rank_bm25 import BM25Okapi  # type: ignore
        self._ids = [c.chunk_id for c in chunks]
        tokenized = [c.text.lower().split() for c in chunks]
        self._corpus = [c.text for c in chunks]
        self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)

    def query(self, text: str, top_k: int = 8) -> list[tuple[str, float]]:
        if not self._bm25 or not self._ids:
            return []
        scores = self._bm25.get_scores(text.lower().split())
        ranked = sorted(zip(self._ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(score)) for cid, score in ranked[:top_k]]
