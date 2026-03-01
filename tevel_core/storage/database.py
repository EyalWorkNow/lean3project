"""SQLite database access layer — synchronous, thread-safe via WAL mode."""
from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

from tevel_core.db.schema import CREATE_SQL
from tevel_core.db.models import (
    Document, DocumentText, Chunk, Entity, EntityMention,
    Relation, Event, Claim, Run,
)
from tevel_core.config import settings


class Database:
    def __init__(self, path: str | None = None):
        self.path = path or settings.db_path
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(CREATE_SQL)

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Documents ─────────────────────────────────────────────────────────────

    def insert_document(self, doc: Document) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?)",
                (doc.doc_id, doc.source_type, doc.source_ref, doc.sha256,
                 doc.created_at, json.dumps(doc.metadata_json)),
            )

    def get_document_by_sha(self, sha256: str) -> Document | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256=?", (sha256,)
            ).fetchone()
        return Document(**{**row, "metadata_json": json.loads(row["metadata_json"])}) if row else None

    def get_document(self, doc_id: str) -> Document | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return Document(**{**row, "metadata_json": json.loads(row["metadata_json"])}) if row else None

    def list_documents(self) -> list[Document]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [Document(**{**r, "metadata_json": json.loads(r["metadata_json"])}) for r in rows]

    def insert_document_text(self, dt: DocumentText) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO document_text VALUES (?,?)",
                (dt.doc_id, dt.normalized_text),
            )

    # ── Chunks ────────────────────────────────────────────────────────────────

    def insert_chunk(self, chunk: Chunk) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO chunks VALUES (?,?,?,?,?,?,?)",
                (chunk.chunk_id, chunk.doc_id, chunk.text, chunk.start_offset,
                 chunk.end_offset, chunk.section_path, chunk.sha256),
            )

    def get_chunks_for_doc(self, doc_id: str) -> list[Chunk]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE doc_id=? ORDER BY start_offset", (doc_id,)).fetchall()
        return [Chunk(**dict(r)) for r in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return Chunk(**dict(row)) if row else None

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        return [Chunk(**dict(r)) for r in rows]

    # ── Entities ──────────────────────────────────────────────────────────────

    def upsert_entity(self, entity: Entity) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?)",
                (entity.entity_id, entity.canonical_name, entity.type,
                 json.dumps(entity.attributes_json), entity.created_at),
            )

    def get_entity(self, entity_id: str) -> Entity | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM entities WHERE entity_id=?", (entity_id,)).fetchone()
        return Entity(**{**row, "attributes_json": json.loads(row["attributes_json"])}) if row else None

    def list_entities(self) -> list[Entity]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM entities ORDER BY canonical_name").fetchall()
        return [Entity(**{**r, "attributes_json": json.loads(r["attributes_json"])}) for r in rows]

    def find_entity_by_name(self, name: str) -> Entity | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE canonical_name=? COLLATE NOCASE", (name,)
            ).fetchone()
        return Entity(**{**row, "attributes_json": json.loads(row["attributes_json"])}) if row else None

    def insert_mention(self, m: EntityMention) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO entity_mentions VALUES (?,?,?,?,?,?,?,?)",
                (m.mention_id, m.entity_id, m.doc_id, m.chunk_id,
                 m.start_offset, m.end_offset, m.surface_form, m.confidence),
            )

    # ── Relations, Events, Claims ─────────────────────────────────────────────

    def insert_relation(self, r: Relation) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO relations VALUES (?,?,?,?,?,?)",
                (r.relation_id, r.src_entity_id, r.type, r.dst_entity_id,
                 json.dumps([e.model_dump() for e in r.evidence]), r.confidence),
            )

    def insert_event(self, e: Event) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,?,?)",
                (e.event_id, e.type, json.dumps(e.participants),
                 json.dumps(e.time_range.model_dump()), e.location_entity_id,
                 json.dumps([ev.model_dump() for ev in e.evidence]), e.confidence),
            )

    def insert_claim(self, c: Claim) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO claims VALUES (?,?,?,?,?)",
                (c.claim_id, c.statement, c.polarity,
                 json.dumps([e.model_dump() for e in c.evidence]), c.confidence),
            )

    def list_claims(self) -> list[Claim]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM claims ORDER BY confidence DESC").fetchall()
        result = []
        for r in rows:
            evs = [EvidencePointer(**ep) for ep in json.loads(r["evidence_json"])]
            result.append(Claim(
                claim_id=r["claim_id"], statement=r["statement"],
                polarity=r["polarity"], evidence=evs, confidence=r["confidence"]
            ))
        return result

    # ── Runs ──────────────────────────────────────────────────────────────────

    def insert_run(self, run: Run) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?)",
                (run.run_id, run.mode, run.status, run.started_at,
                 run.finished_at, json.dumps(run.trace)),
            )

    def update_run(self, run: Run) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE runs SET status=?, finished_at=?, trace_json=? WHERE run_id=?",
                (run.status, run.finished_at, json.dumps(run.trace), run.run_id),
            )

    def get_run(self, run_id: str) -> Run | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            return None
        return Run(
            run_id=row["run_id"], mode=row["mode"], status=row["status"],
            started_at=row["started_at"], finished_at=row["finished_at"],
            trace=json.loads(row["trace_json"]),
        )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT run_id,mode,status,started_at,finished_at FROM runs ORDER BY started_at DESC LIMIT ?",
                (limit,)
            ).fetchall()
        return [dict(r) for r in rows]


# Module-level singleton
from tevel_core.db.models import EvidencePointer  # noqa: E402 (avoids circular)
_db: Database | None = None


def get_db() -> Database:
    global _db
    if _db is None:
        _db = Database()
    return _db
