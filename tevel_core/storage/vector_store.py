"""ChromaDB vector store wrapper with TF-IDF fallback."""
from __future__ import annotations
import hashlib
import math
from collections import Counter
from typing import Any

from tevel_core.config import settings


class VectorStore:
    """Minimal wrapper that tries ChromaDB first, falls back to TF-IDF cosine."""

    def __init__(self, path: str | None = None):
        self.path = path or settings.chroma_path
        self._chroma_available = False
        self._client: Any = None
        self._collection: Any = None
        self._tfidf_docs: dict[str, str] = {}   # chunk_id → text fallback
        self._try_init_chroma()

    def _try_init_chroma(self) -> None:
        try:
            import chromadb  # type: ignore
            self._client = chromadb.PersistentClient(path=self.path)
            self._collection = self._client.get_or_create_collection(
                "chunks",
                metadata={"hnsw:space": "cosine"},
            )
            self._chroma_available = True
        except Exception:
            self._chroma_available = False

    # ── Public API ────────────────────────────────────────────────────────────

    def add_chunk(self, chunk_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._tfidf_docs[chunk_id] = text
        if self._chroma_available:
            try:
                self._collection.upsert(
                    ids=[chunk_id],
                    documents=[text],
                    metadatas=[metadata or {}],
                )
            except Exception:
                pass

    def query(self, query_text: str, top_k: int = 8) -> list[tuple[str, float]]:
        """Returns list of (chunk_id, score) sorted by descending score."""
        if self._chroma_available:
            try:
                result = self._collection.query(
                    query_texts=[query_text],
                    n_results=min(top_k, max(1, self._collection.count())),
                )
                ids = result["ids"][0]
                distances = result["distances"][0]
                # chroma cosine distance → similarity
                return [(cid, 1.0 - d) for cid, d in zip(ids, distances)]
            except Exception:
                pass
        # Fallback: TF-IDF cosine
        return self._tfidf_query(query_text, top_k)

    def count(self) -> int:
        if self._chroma_available:
            try:
                return self._collection.count()
            except Exception:
                pass
        return len(self._tfidf_docs)

    # ── TF-IDF fallback ───────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()

    def _tfidf_vec(self, tokens: list[str]) -> dict[str, float]:
        n = len(self._tfidf_docs) + 1
        tf = Counter(tokens)
        vec: dict[str, float] = {}
        for term, count in tf.items():
            df = sum(1 for t in self._tfidf_docs.values() if term in t.lower().split()) + 1
            vec[term] = (count / len(tokens)) * math.log(n / df)
        return vec

    def _cosine(self, a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(a.get(t, 0) * b.get(t, 0) for t in a)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if not norm_a or not norm_b:
            return 0.0
        return dot / (norm_a * norm_b)

    def _tfidf_query(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q_tokens = self._tokenize(query)
        q_vec = self._tfidf_vec(q_tokens)
        scores: list[tuple[str, float]] = []
        for cid, text in self._tfidf_docs.items():
            d_vec = self._tfidf_vec(self._tokenize(text))
            scores.append((cid, self._cosine(q_vec, d_vec)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# Module-level singleton
_vs: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _vs
    if _vs is None:
        _vs = VectorStore()
    return _vs
