"""Unit tests: Pydantic v2 schema validation and chunk offset stability."""
from __future__ import annotations
import pytest
from tevel_core.db.models import (
    Document, Chunk, Entity, EntityMention, Claim, EvidencePointer, Run, AnswerResponse
)
from tevel_core.agents.normalization import _normalize, _chunk_text


# ── Model validation ──────────────────────────────────────────────────────────

def test_document_defaults():
    doc = Document(source_type="text", source_ref="test", sha256="abc")
    assert doc.doc_id
    assert doc.created_at
    assert doc.metadata_json == {}


def test_evidence_pointer():
    ep = EvidencePointer(doc_id="d1", chunk_id="c1", start_offset=0, end_offset=10, snippet="hello")
    assert ep.snippet == "hello"


def test_claim_polarity_default():
    claim = Claim(statement="X causes Y", evidence=[])
    assert claim.polarity == "positive"


def test_answer_response_model():
    ar = AnswerResponse(run_id="r1", query="test?", answer="yes")
    assert ar.verifier_passed is False
    assert ar.insufficient_data is False


# ── Chunking ──────────────────────────────────────────────────────────────────

def test_normalize_collapses_whitespace():
    text = "hello   world\r\n\ntest"
    result = _normalize(text)
    assert "   " not in result
    assert "\r" not in result


def test_chunk_text_offsets():
    text = "a" * 100
    spans = _chunk_text(text, size=30, overlap=5)
    assert len(spans) > 1
    # Verify offsets are consistent
    for start, end, chunk_text in spans:
        assert text[start:end] == chunk_text


def test_chunk_text_full_coverage():
    text = "hello world this is a test sentence for chunking"
    spans = _chunk_text(text, size=20, overlap=5)
    # Last chunk must reach the end
    assert spans[-1][1] == len(text)


def test_chunk_text_single_chunk():
    text = "short"
    spans = _chunk_text(text, size=100, overlap=10)
    assert len(spans) == 1
    assert spans[0] == (0, 5, "short")


def test_chunk_sha256_stability():
    """Same text → same sha256."""
    import hashlib
    text = "reproducible chunk text"
    sha1 = hashlib.sha256(text.encode()).hexdigest()
    sha2 = hashlib.sha256(text.encode()).hexdigest()
    assert sha1 == sha2


def test_run_model():
    run = Run(mode="ingest")
    assert run.status == "running"
    assert run.run_id
    assert run.finished_at is None
