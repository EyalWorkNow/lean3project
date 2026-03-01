"""
EntitySchemaExtractorAgent — LLM-powered entity mention extraction with evidence pointers.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Entity, EntityMention, Chunk, EvidencePointer
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client, LLMError


_SYSTEM = """You are a strict information-extraction engine.
Extract named entity mentions from the text.
Output ONLY valid JSON. No prose.
Every mention MUST include exact character offsets within the provided text.
If you are unsure, omit the item. Never invent information."""

_SCHEMA = {
    "type": "object",
    "required": ["entities"],
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["surface_form", "type", "canonical_name", "start_offset", "end_offset", "confidence"],
                "properties": {
                    "surface_form": {"type": "string"},
                    "canonical_name": {"type": "string"},
                    "type": {"type": "string"},
                    "start_offset": {"type": "integer"},
                    "end_offset": {"type": "integer"},
                    "confidence": {"type": "number"},
                },
            },
        }
    },
}

_USER_TMPL = """doc_id: {doc_id}
chunk_id: {chunk_id}
start_offset_of_chunk: {chunk_start}

TEXT (offsets are relative to this chunk):
\"\"\"
{text}
\"\"\"

Extract all named entity mentions. For each, return:
- surface_form: exact text as it appears
- canonical_name: normalized form (e.g. "USA" → "United States")
- type: one of [PERSON, ORG, PLACE, CHEMICAL, GENE, PROTEIN, DRUG, CONCEPT, OTHER]
- start_offset: character index in the TEXT above (0-based)
- end_offset: character index (exclusive)
- confidence: 0.0–1.0

Output JSON only."""


class EntitySchemaExtractorAgent(AgentBase):
    name = "entity_extractor"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm or get_llm_client())

    def run(self, chunks: list[Chunk]) -> dict[str, Any]:  # type: ignore[override]
        all_mentions: list[EntityMention] = []
        entities_created: list[Entity] = []

        for chunk in chunks:
            user_prompt = _USER_TMPL.format(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                chunk_start=chunk.start_offset,
                text=chunk.text[:2000],  # guard against huge chunks
            )
            try:
                resp = self.llm.generate_json(_SYSTEM, user_prompt, schema=_SCHEMA)
            except LLMError as e:
                self.log.warning("LLM failed for chunk %s: %s", chunk.chunk_id, e)
                continue

            for item in resp.get("entities", []):
                try:
                    canonical = item["canonical_name"].strip()
                    entity = self.db.find_entity_by_name(canonical)
                    if not entity:
                        entity = Entity(
                            canonical_name=canonical,
                            type=item.get("type", "OTHER"),
                        )
                        self.db.upsert_entity(entity)
                        entities_created.append(entity)

                    mention = EntityMention(
                        entity_id=entity.entity_id,
                        doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id,
                        start_offset=chunk.start_offset + item.get("start_offset", 0),
                        end_offset=chunk.start_offset + item.get("end_offset", 0),
                        surface_form=item.get("surface_form", canonical),
                        confidence=float(item.get("confidence", 1.0)),
                    )
                    self.db.insert_mention(mention)
                    all_mentions.append(mention)
                except Exception as exc:
                    self.log.warning("Skipping bad entity item: %s — %s", item, exc)

        self.log.info("Extracted %d mentions, %d new entities", len(all_mentions), len(entities_created))
        return {"mention_count": len(all_mentions), "new_entity_count": len(entities_created)}
