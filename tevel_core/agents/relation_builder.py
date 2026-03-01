"""
RelationEventBuilderAgent — extracts typed relations and events with evidence pointers.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Relation, Event, TimeRange, EvidencePointer, Chunk
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client, LLMError


_SYSTEM = """You are a relation and event extraction engine.
Given entity names known in this document and a text chunk, extract:
1. Binary relations between entities (with typed predicate)
2. Events (with participants, optional time range)
Output ONLY valid JSON. No prose.
Every item MUST include an evidence pointer (doc_id, chunk_id, offsets, snippet).
Omit any item you cannot ground in the text."""

_SCHEMA = {
    "type": "object",
    "required": ["relations", "events"],
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["src_entity", "type", "dst_entity", "evidence"],
                "properties": {
                    "src_entity": {"type": "string"},
                    "type": {"type": "string"},
                    "dst_entity": {"type": "string"},
                    "confidence": {"type": "number"},
                    "evidence": {
                        "type": "object",
                        "required": ["doc_id", "chunk_id", "start_offset", "end_offset", "snippet"],
                        "properties": {
                            "doc_id": {"type": "string"}, "chunk_id": {"type": "string"},
                            "start_offset": {"type": "integer"}, "end_offset": {"type": "integer"},
                            "snippet": {"type": "string"},
                        },
                    },
                },
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type", "participants", "evidence"],
                "properties": {
                    "type": {"type": "string"},
                    "participants": {"type": "array", "items": {"type": "string"}},
                    "time_range": {"type": "object"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "object"},
                },
            },
        },
    },
}

_USER_TMPL = """doc_id: {doc_id}
chunk_id: {chunk_id}

Known entities in this document (canonical names):
{entity_names}

TEXT:
\"\"\"
{text}
\"\"\"

Extract relations and events. Use exact entity canonical names from the list above when possible.
Return JSON only."""


class RelationEventBuilderAgent(AgentBase):
    name = "relation_builder"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm or get_llm_client())

    def run(self, chunks: list[Chunk]) -> dict[str, Any]:  # type: ignore[override]
        total_relations = 0
        total_events = 0
        entities = self.db.list_entities()
        entity_names = [e.canonical_name for e in entities[:100]]  # guard context

        for chunk in chunks:
            user_prompt = _USER_TMPL.format(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                entity_names="\n".join(f"- {n}" for n in entity_names),
                text=chunk.text[:2000],
            )
            try:
                resp = self.llm.generate_json(_SYSTEM, user_prompt, schema=_SCHEMA)
            except LLMError as e:
                self.log.warning("RelationBuilder LLM failed chunk=%s: %s", chunk.chunk_id, e)
                continue

            for rel_item in resp.get("relations", []):
                try:
                    src = self.db.find_entity_by_name(rel_item["src_entity"])
                    dst = self.db.find_entity_by_name(rel_item["dst_entity"])
                    if not src or not dst:
                        continue
                    ev_raw = rel_item.get("evidence", {})
                    evidence = EvidencePointer(
                        doc_id=ev_raw.get("doc_id", chunk.doc_id),
                        chunk_id=ev_raw.get("chunk_id", chunk.chunk_id),
                        start_offset=ev_raw.get("start_offset", chunk.start_offset),
                        end_offset=ev_raw.get("end_offset", chunk.end_offset),
                        snippet=ev_raw.get("snippet", ""),
                    )
                    relation = Relation(
                        src_entity_id=src.entity_id,
                        type=rel_item.get("type", "related_to"),
                        dst_entity_id=dst.entity_id,
                        evidence=[evidence],
                        confidence=float(rel_item.get("confidence", 1.0)),
                    )
                    self.db.insert_relation(relation)
                    total_relations += 1
                except Exception as exc:
                    self.log.warning("Bad relation item: %s", exc)

            for ev_item in resp.get("events", []):
                try:
                    ev_raw = ev_item.get("evidence", {})
                    evidence = EvidencePointer(
                        doc_id=ev_raw.get("doc_id", chunk.doc_id),
                        chunk_id=ev_raw.get("chunk_id", chunk.chunk_id),
                        start_offset=ev_raw.get("start_offset", chunk.start_offset),
                        end_offset=ev_raw.get("end_offset", chunk.end_offset),
                        snippet=ev_raw.get("snippet", ""),
                    )
                    event = Event(
                        type=ev_item.get("type", "event"),
                        participants=ev_item.get("participants", []),
                        time_range=TimeRange(**ev_item.get("time_range", {})),
                        evidence=[evidence],
                        confidence=float(ev_item.get("confidence", 1.0)),
                    )
                    self.db.insert_event(event)
                    total_events += 1
                except Exception as exc:
                    self.log.warning("Bad event item: %s", exc)

        self.log.info("Relations: %d, Events: %d", total_relations, total_events)
        return {"relations": total_relations, "events": total_events}
