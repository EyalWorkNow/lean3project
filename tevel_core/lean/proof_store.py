"""
TEVEL Lean 3 Proof Store
=========================
SQLite-backed persistence layer for proof obligations, proof results,
and proof traces.

Schema
------
proof_obligations
    obligation_id PK
    claim_id      → claims.claim_id
    lean_name     (identifier in the .lean file)
    lean_statement
    created_at

proof_results
    result_id     PK
    obligation_id → proof_obligations
    run_id        → runs.run_id
    status        (pending | proved | sorry | failed | skipped)
    exit_code     INT
    errors_json
    warnings_json
    sorry_count   INT
    elapsed_s     REAL
    lean_file_path
    created_at

proof_run_log
    log_id PK
    run_id
    lean_file_path
    source_sha256
    status
    created_at
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from typing import Any, Generator

from tevel_core.lean.runner import LeanRunResult, LeanError
from tevel_core.config import settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uid() -> str:
    return str(uuid.uuid4())


# ── DDL ───────────────────────────────────────────────────────────────────────

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS proof_obligations (
    obligation_id   TEXT PRIMARY KEY,
    claim_id        TEXT NOT NULL,
    lean_name       TEXT NOT NULL,
    lean_statement  TEXT NOT NULL,
    polarity        TEXT NOT NULL DEFAULT 'positive',
    confidence      REAL NOT NULL DEFAULT 1.0,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proof_results (
    result_id       TEXT PRIMARY KEY,
    obligation_id   TEXT NOT NULL REFERENCES proof_obligations(obligation_id),
    run_id          TEXT NOT NULL,
    status          TEXT NOT NULL,
    exit_code       INTEGER NOT NULL DEFAULT -1,
    errors_json     TEXT NOT NULL DEFAULT '[]',
    warnings_json   TEXT NOT NULL DEFAULT '[]',
    sorry_count     INTEGER NOT NULL DEFAULT 0,
    elapsed_s       REAL NOT NULL DEFAULT 0.0,
    lean_file_path  TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proof_run_log (
    log_id          TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    lean_file_path  TEXT NOT NULL,
    source_sha256   TEXT NOT NULL,
    status          TEXT NOT NULL,
    error_count     INTEGER NOT NULL DEFAULT 0,
    sorry_count     INTEGER NOT NULL DEFAULT 0,
    elapsed_s       REAL NOT NULL DEFAULT 0.0,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_po_claim ON proof_obligations(claim_id);
CREATE INDEX IF NOT EXISTS idx_pr_obligation ON proof_results(obligation_id);
CREATE INDEX IF NOT EXISTS idx_prl_run ON proof_run_log(run_id);
"""

# ── Status enum strings ───────────────────────────────────────────────────────

class ProofStatus:
    PENDING  = "pending"
    PROVED   = "proved"        # exit 0, no sorry, no errors
    SORRY    = "sorry"         # exit 0 but uses sorry placeholder
    FAILED   = "failed"        # Lean compilation error
    SKIPPED  = "skipped"       # Lean binary not available
    TIMEOUT  = "timeout"


# ── ProofStore class ──────────────────────────────────────────────────────────

class ProofStore:
    """
    Manages persistence of proof obligations and results.

    Usage::

        store = ProofStore()
        ob_id = store.insert_obligation(claim_id="c1", lean_name="prop_foo",
                                        lean_statement="true", ...)
        store.insert_result(obligation_id=ob_id, run_id="r1", lean_result=result)
        summary = store.summary()
    """

    def __init__(self, db_path: str | None = None) -> None:
        self.path = db_path or settings.db_path
        self._init_schema()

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

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_DDL)

    # ── Obligations ───────────────────────────────────────────────────────────

    def insert_obligation(
        self,
        claim_id: str,
        lean_name: str,
        lean_statement: str,
        polarity: str = "positive",
        confidence: float = 1.0,
    ) -> str:
        ob_id = _uid()
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO proof_obligations VALUES (?,?,?,?,?,?,?)",
                (ob_id, claim_id, lean_name, lean_statement, polarity, confidence, _now()),
            )
        return ob_id

    def get_obligation(self, obligation_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM proof_obligations WHERE obligation_id=?",
                (obligation_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_obligations(self, claim_id: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if claim_id:
                rows = conn.execute(
                    "SELECT * FROM proof_obligations WHERE claim_id=? ORDER BY created_at",
                    (claim_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM proof_obligations ORDER BY created_at"
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Results ───────────────────────────────────────────────────────────────

    def insert_result(
        self,
        obligation_id: str,
        run_id: str,
        lean_result: LeanRunResult,
    ) -> str:
        result_id = _uid()
        if lean_result.timed_out:
            status = ProofStatus.TIMEOUT
        elif not lean_result.success:
            status = ProofStatus.FAILED
        elif lean_result.sorry_count > 0:
            status = ProofStatus.SORRY
        else:
            status = ProofStatus.PROVED

        errors_json = json.dumps([
            {"kind": e.kind, "line": e.line, "col": e.col, "message": e.message}
            for e in lean_result.errors
        ])
        warnings_json = json.dumps([
            {"kind": w.kind, "line": w.line, "col": w.col, "message": w.message}
            for w in lean_result.warnings
        ])

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO proof_results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (result_id, obligation_id, run_id, status,
                 lean_result.exit_code, errors_json, warnings_json,
                 lean_result.sorry_count, lean_result.elapsed_seconds,
                 lean_result.lean_file, _now()),
            )
        return result_id

    def get_latest_result(self, obligation_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM proof_results WHERE obligation_id=? ORDER BY created_at DESC LIMIT 1",
                (obligation_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["errors"] = json.loads(d.pop("errors_json", "[]"))
        d["warnings"] = json.loads(d.pop("warnings_json", "[]"))
        return d

    # ── Run log ───────────────────────────────────────────────────────────────

    def log_run(
        self,
        run_id: str,
        lean_file_path: str,
        source_sha256: str,
        lean_result: LeanRunResult,
    ) -> str:
        log_id = _uid()
        if lean_result.timed_out:
            status = ProofStatus.TIMEOUT
        elif lean_result.success and lean_result.sorry_count == 0:
            status = ProofStatus.PROVED
        elif lean_result.success:
            status = ProofStatus.SORRY
        else:
            status = ProofStatus.FAILED

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO proof_run_log VALUES (?,?,?,?,?,?,?,?,?)",
                (log_id, run_id, lean_file_path, source_sha256, status,
                 len(lean_result.errors), lean_result.sorry_count,
                 lean_result.elapsed_seconds, _now()),
            )
        return log_id

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Aggregate proof statistics across all obligations."""
        with self._conn() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM proof_obligations"
            ).scalar() or 0

            status_counts = {}
            for row in conn.execute(
                """SELECT pr.status, COUNT(*) as cnt
                   FROM proof_results pr
                   INNER JOIN (
                     SELECT obligation_id, MAX(created_at) as mx
                     FROM proof_results GROUP BY obligation_id
                   ) latest ON pr.obligation_id=latest.obligation_id
                           AND pr.created_at=latest.mx
                   GROUP BY pr.status"""
            ).fetchall():
                status_counts[row["status"]] = row["cnt"]

        proved = status_counts.get(ProofStatus.PROVED, 0)
        sorry = status_counts.get(ProofStatus.SORRY, 0)
        failed = status_counts.get(ProofStatus.FAILED, 0)
        timeout = status_counts.get(ProofStatus.TIMEOUT, 0)

        return {
            "total_obligations": total,
            "proved": proved,
            "sorry": sorry,
            "failed": failed,
            "timeout": timeout,
            "pending": max(0, total - proved - sorry - failed - timeout),
            "proof_rate": round(proved / max(total, 1), 3),
        }

    def proved_claim_ids(self) -> list[str]:
        """Return claim_ids whose obligation was PROVED (no sorry)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT po.claim_id
                   FROM proof_obligations po
                   INNER JOIN proof_results pr ON po.obligation_id = pr.obligation_id
                   WHERE pr.status = 'proved'
                   ORDER BY po.created_at"""
            ).fetchall()
        return [r["claim_id"] for r in rows]


# ── Module-level singleton ────────────────────────────────────────────────────
_store: ProofStore | None = None


def get_proof_store() -> ProofStore:
    global _store
    if _store is None:
        _store = ProofStore()
    return _store
