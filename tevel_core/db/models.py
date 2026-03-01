"""Pydantic v2 models mirroring the SQLite schema."""
from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field
import uuid
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uid() -> str:
    return str(uuid.uuid4())


# ── Evidence pointer (shared) ─────────────────────────────────────────────────

class EvidencePointer(BaseModel):
    doc_id: str
    chunk_id: str
    start_offset: int
    end_offset: int
    snippet: str = ""          # short quoted text from chunk


# ── Documents & Chunks ────────────────────────────────────────────────────────

class Document(BaseModel):
    doc_id: str = Field(default_factory=_uid)
    source_type: str                      # file | text | url
    source_ref: str
    sha256: str
    created_at: str = Field(default_factory=_now)
    metadata_json: dict[str, Any] = {}


class DocumentText(BaseModel):
    doc_id: str
    normalized_text: str


class Chunk(BaseModel):
    chunk_id: str = Field(default_factory=_uid)
    doc_id: str
    text: str
    start_offset: int
    end_offset: int
    section_path: str = ""
    sha256: str = ""


# ── Entities ──────────────────────────────────────────────────────────────────

class Entity(BaseModel):
    entity_id: str = Field(default_factory=_uid)
    canonical_name: str
    type: str                 # PERSON | ORG | CONCEPT | CHEMICAL | etc.
    attributes_json: dict[str, Any] = {}
    created_at: str = Field(default_factory=_now)


class EntityMention(BaseModel):
    mention_id: str = Field(default_factory=_uid)
    entity_id: str
    doc_id: str
    chunk_id: str
    start_offset: int
    end_offset: int
    surface_form: str
    confidence: float = 1.0


# ── Relations, Events, Claims ─────────────────────────────────────────────────

class Relation(BaseModel):
    relation_id: str = Field(default_factory=_uid)
    src_entity_id: str
    type: str                 # causes | inhibits | associated_with | etc.
    dst_entity_id: str
    evidence: list[EvidencePointer] = []
    confidence: float = 1.0


class TimeRange(BaseModel):
    start: str | None = None
    end: str | None = None
    text: str | None = None


class Event(BaseModel):
    event_id: str = Field(default_factory=_uid)
    type: str
    participants: list[str] = []          # entity_ids
    time_range: TimeRange = TimeRange()
    location_entity_id: str | None = None
    evidence: list[EvidencePointer] = []
    confidence: float = 1.0


class Claim(BaseModel):
    claim_id: str = Field(default_factory=_uid)
    statement: str
    polarity: str = "positive"           # positive | negative | uncertain
    evidence: list[EvidencePointer] = []
    confidence: float = 1.0


# ── Runs ──────────────────────────────────────────────────────────────────────

class Run(BaseModel):
    run_id: str = Field(default_factory=_uid)
    mode: str                             # ingest | query | reindex
    status: str = "running"              # running | done | failed
    started_at: str = Field(default_factory=_now)
    finished_at: str | None = None
    trace: dict[str, Any] = {}


# ── Retrieval / Answer contracts ──────────────────────────────────────────────

class EvidenceBundle(BaseModel):
    query: str
    top_chunks: list[Chunk] = []
    top_entities: list[Entity] = []
    top_claims: list[Claim] = []
    citations: list[EvidencePointer] = []
    retrieval_scores: dict[str, float] = {}


class AnswerResponse(BaseModel):
    run_id: str
    query: str
    answer: str
    insufficient_data: bool = False
    insufficient_reason: str = ""
    citations: list[EvidencePointer] = []
    uncertainty: str = ""
    evidence_bundle_summary: dict[str, Any] = {}
    verifier_passed: bool = False
    verifier_notes: list[str] = []
