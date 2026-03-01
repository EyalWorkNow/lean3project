"""
IngestionAgent — reads files/text, computes sha256, deduplicates, stores provenance.
Supports: .txt, .pdf  (extensible)
"""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Document
from tevel_core.storage.database import get_db


class IngestionAgent(AgentBase):
    name = "ingestion"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm)

    def run(self, source: str | Path, source_type: str = "file", metadata: dict | None = None) -> dict[str, Any]:  # type: ignore[override]
        source = Path(source) if source_type == "file" else source
        raw_text, source_ref = self._read_source(source, source_type)
        sha = hashlib.sha256(raw_text.encode("utf-8", errors="replace")).hexdigest()

        existing = self.db.get_document_by_sha(sha)
        if existing:
            self.log.info("Document already ingested (sha=%s, doc_id=%s)", sha[:12], existing.doc_id)
            return {"doc_id": existing.doc_id, "status": "duplicate", "sha256": sha}

        doc = Document(
            source_type=source_type,
            source_ref=str(source_ref),
            sha256=sha,
            metadata_json=metadata or {},
        )
        self.db.insert_document(doc)
        self.log.info("Ingested doc_id=%s sha=%s", doc.doc_id, sha[:12])
        return {"doc_id": doc.doc_id, "status": "new", "sha256": sha, "char_count": len(raw_text), "raw_text": raw_text}

    def _read_source(self, source: Any, source_type: str) -> tuple[str, str]:
        if source_type == "text":
            return str(source), "<inline>"
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Source file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._read_pdf(path), str(path)
        # Default: read as UTF-8 text
        return path.read_text(encoding="utf-8", errors="replace"), str(path)

    @staticmethod
    def _read_pdf(path: Path) -> str:
        try:
            from pypdf import PdfReader  # type: ignore
            reader = PdfReader(str(path))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n\n".join(pages)
        except ImportError:
            raise ImportError("pypdf is required for PDF ingestion: pip install pypdf")
