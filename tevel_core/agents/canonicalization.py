"""
CanonicalizationDedupAgent — merges duplicate entities with LLM justification.
"""
from __future__ import annotations
from typing import Any

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Entity
from tevel_core.storage.database import get_db
from tevel_core.llm.client import get_llm_client, LLMError


_SYSTEM = """You are an entity canonicalization engine.
Given a list of entity names, identify which are duplicates (same real-world referent).
Output ONLY valid JSON. No prose. Only merge if you are certain."""

_SCHEMA = {
    "type": "object",
    "required": ["merges"],
    "properties": {
        "merges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["keep_name", "aliases", "justification"],
                "properties": {
                    "keep_name": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "justification": {"type": "string"},
                },
            },
        }
    },
}


class CanonicalizationDedupAgent(AgentBase):
    name = "canonicalization"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm or get_llm_client())

    def run(self) -> dict[str, Any]:  # type: ignore[override]
        entities = self.db.list_entities()
        if len(entities) < 2:
            return {"merges": 0, "entities": len(entities)}

        # Batch names into groups of 50 to fit context
        BATCH = 50
        total_merges = 0

        for i in range(0, len(entities), BATCH):
            batch = entities[i : i + BATCH]
            names = [e.canonical_name for e in batch]
            user_prompt = (
                "Entity names to deduplicate:\n"
                + "\n".join(f"- {n}" for n in names)
                + "\n\nReturn merges array. If none, return {\"merges\": []}."
            )
            try:
                resp = self.llm.generate_json(_SYSTEM, user_prompt, schema=_SCHEMA)
            except LLMError as e:
                self.log.warning("Canonicalization LLM failed: %s", e)
                continue

            for merge in resp.get("merges", []):
                keep_name = merge.get("keep_name", "")
                aliases = merge.get("aliases", [])
                keep_entity = self.db.find_entity_by_name(keep_name)
                if not keep_entity:
                    continue
                for alias in aliases:
                    alias_entity = self.db.find_entity_by_name(alias)
                    if alias_entity and alias_entity.entity_id != keep_entity.entity_id:
                        # Merge: just update canonical_name attributes (in production, redirect FKs)
                        alias_entity.canonical_name = keep_name
                        alias_entity.attributes_json["merged_from"] = alias
                        alias_entity.attributes_json["merge_justification"] = merge.get("justification", "")
                        self.db.upsert_entity(alias_entity)
                        total_merges += 1

        self.log.info("Merges: %d", total_merges)
        return {"merges": total_merges, "entities_after": len(self.db.list_entities())}
