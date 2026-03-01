"""
NormalizationChunkingAgent — cleans text, produces stable fixed-size chunks with offsets.
"""
from __future__ import annotations
import hashlib
import re
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Chunk, DocumentText
from tevel_core.storage.database import get_db
from tevel_core.storage.vector_store import get_vector_store
from tevel_core.config import settings


def _normalize(text: str) -> str:
    """Basic normalization: collapse whitespace, remove null bytes."""
    text = text.replace("\x00", "")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _chunk_text(text: str, size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Returns list of (start_offset, end_offset, chunk_text)."""
    result = []
    step = max(1, size - overlap)
    pos = 0
    while pos < len(text):
        end = min(pos + size, len(text))
        result.append((pos, end, text[pos:end]))
        if end == len(text):
            break
        pos += step
    return result


class NormalizationChunkingAgent(AgentBase):
    name = "normalization"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm)

    def run(self, doc_id: str, raw_text: str) -> dict[str, Any]:  # type: ignore[override]
        normed = _normalize(raw_text)
        self.db.insert_document_text(DocumentText(doc_id=doc_id, normalized_text=normed))

        vs = get_vector_store()
        chunk_size = settings.chunk_size
        overlap = settings.chunk_overlap

        spans = _chunk_text(normed, chunk_size, overlap)
        chunks: list[Chunk] = []
        for start, end, text in spans:
            sha = hashlib.sha256(text.encode()).hexdigest()
            chunk = Chunk(
                doc_id=doc_id,
                text=text,
                start_offset=start,
                end_offset=end,
                sha256=sha,
            )
            self.db.insert_chunk(chunk)
            vs.add_chunk(chunk.chunk_id, text, {"doc_id": doc_id})
            chunks.append(chunk)

        self.log.info("doc_id=%s → %d chunks (size=%d overlap=%d)", doc_id, len(chunks), chunk_size, overlap)
        return {"doc_id": doc_id, "chunk_count": len(chunks), "chunks": chunks, "normalized_length": len(normed)}
