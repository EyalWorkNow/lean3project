"""SQLite DDL — run once at startup."""
CREATE_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    source_type  TEXT NOT NULL,          -- file | text | url
    source_ref   TEXT NOT NULL,
    sha256       TEXT NOT NULL UNIQUE,
    created_at   TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS document_text (
    doc_id          TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    normalized_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    text         TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset   INTEGER NOT NULL,
    section_path TEXT NOT NULL DEFAULT '',
    sha256       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id      TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    type           TEXT NOT NULL,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_mentions (
    mention_id   TEXT PRIMARY KEY,
    entity_id    TEXT NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_id     TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    start_offset INTEGER NOT NULL,
    end_offset   INTEGER NOT NULL,
    surface_form TEXT NOT NULL,
    confidence   REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS relations (
    relation_id   TEXT PRIMARY KEY,
    src_entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    type          TEXT NOT NULL,
    dst_entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    evidence_json TEXT NOT NULL DEFAULT '[]',
    confidence    REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS events (
    event_id           TEXT PRIMARY KEY,
    type               TEXT NOT NULL,
    participants_json  TEXT NOT NULL DEFAULT '[]',
    time_range_json    TEXT NOT NULL DEFAULT '{}',
    location_entity_id TEXT REFERENCES entities(entity_id),
    evidence_json      TEXT NOT NULL DEFAULT '[]',
    confidence         REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id      TEXT PRIMARY KEY,
    statement     TEXT NOT NULL,
    polarity      TEXT NOT NULL DEFAULT 'positive',  -- positive | negative | uncertain
    evidence_json TEXT NOT NULL DEFAULT '[]',
    confidence    REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    mode        TEXT NOT NULL,   -- ingest | query | reindex
    status      TEXT NOT NULL,   -- running | done | failed
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    trace_json  TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_mentions_chunk ON entity_mentions(chunk_id);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_relations_src ON relations(src_entity_id);
CREATE INDEX IF NOT EXISTS idx_relations_dst ON relations(dst_entity_id);
"""
