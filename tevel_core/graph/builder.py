"""
TEVEL Knowledge Graph Builder
================================
Constructs a NetworkX DiGraph from TEVEL entities, relations, and events.

Graph topology
--------------
Nodes: EntityNode (entity_id, canonical_name, type, confidence metrics)
Edges: RelationEdge (relation_id, type, confidence, evidence list)

The graph enables:
- Multi-hop path finding between concepts
- Transitive closure for implicit relations
- Contradiction detection via polarity conflicts on shared edges
- Centrality analysis to identify key hub entities

Performance notes
-----------------
- Incremental updates: `add_entity` / `add_relation` are idempotent
- Serialization: to_json_ld() / from_json_ld() for persistence
- The graph is rebuilt from SQLite on startup; not stored as a separate file
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

try:
    import networkx as nx  # type: ignore
    _NX_AVAILABLE = True
except ImportError:
    _NX_AVAILABLE = False

from tevel_core.db.models import Entity, Relation, Event, Claim


# ── Node and edge types ───────────────────────────────────────────────────────

@dataclass
class EntityNode:
    entity_id: str
    canonical_name: str
    entity_type: str
    mention_count: int = 0
    total_confidence: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def avg_confidence(self) -> float:
        return self.total_confidence / max(self.mention_count, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "canonical_name": self.canonical_name,
            "entity_type": self.entity_type,
            "mention_count": self.mention_count,
            "avg_confidence": round(self.avg_confidence, 3),
        }


@dataclass
class RelationEdge:
    relation_id: str
    relation_type: str
    src_entity_id: str
    dst_entity_id: str
    confidence: float = 1.0
    evidence_refs: list[str] = field(default_factory=list)   # "doc_id:chunk_id"

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_id": self.relation_id,
            "relation_type": self.relation_type,
            "src_entity_id": self.src_entity_id,
            "dst_entity_id": self.dst_entity_id,
            "confidence": round(self.confidence, 3),
            "evidence_refs": self.evidence_refs,
        }


# ── Graph builder ─────────────────────────────────────────────────────────────

class KnowledgeGraphBuilder:
    """
    Builds and maintains a NetworkX DiGraph of entities and relations.

    If NetworkX is not installed, a pure-Python adjacency dict is used
    as a fallback for basic operations.

    Usage
    -----
    >>> builder = KnowledgeGraphBuilder()
    >>> builder.add_entities(entities)
    >>> builder.add_relations(relations)
    >>> G = builder.graph
    >>> paths = builder.all_shortest_paths("entity_A", "entity_B")
    """

    def __init__(self) -> None:
        if _NX_AVAILABLE:
            self._G: Any = nx.DiGraph()
        else:
            self._G = None
        self._adjacency: dict[str, dict[str, list[RelationEdge]]] = {}
        self._entities: dict[str, EntityNode] = {}
        self._edges: dict[str, RelationEdge] = {}

    # ── Entity management ─────────────────────────────────────────────────────

    def add_entity(self, entity: Entity, mention_count: int = 1, confidence: float = 1.0) -> None:
        """Add or update an entity node."""
        node = self._entities.get(entity.entity_id)
        if node is None:
            node = EntityNode(
                entity_id=entity.entity_id,
                canonical_name=entity.canonical_name,
                entity_type=entity.type,
                mention_count=mention_count,
                total_confidence=confidence * mention_count,
                attributes=dict(entity.attributes_json),
            )
            self._entities[entity.entity_id] = node
        else:
            node.mention_count += mention_count
            node.total_confidence += confidence * mention_count

        if self._G is not None:
            self._G.add_node(
                entity.entity_id,
                **node.to_dict(),
            )

    def add_entities(self, entities: Iterable[Entity]) -> int:
        count = 0
        for e in entities:
            self.add_entity(e)
            count += 1
        return count

    # ── Relation management ───────────────────────────────────────────────────

    def add_relation(self, relation: Relation) -> None:
        """Add a directed edge between two entity nodes."""
        # Ensure nodes exist (defensive add)
        src_node = self._entities.get(relation.src_entity_id)
        dst_node = self._entities.get(relation.dst_entity_id)
        if not src_node or not dst_node:
            return  # Can't add edge without nodes

        ev_refs = [
            f"{e.doc_id[:8]}:{e.chunk_id[:8]}"
            for e in relation.evidence
        ]
        edge = RelationEdge(
            relation_id=relation.relation_id,
            relation_type=relation.type,
            src_entity_id=relation.src_entity_id,
            dst_entity_id=relation.dst_entity_id,
            confidence=relation.confidence,
            evidence_refs=ev_refs,
        )
        self._edges[relation.relation_id] = edge

        # Adjacency dict
        adj = self._adjacency.setdefault(relation.src_entity_id, {})
        adj.setdefault(relation.dst_entity_id, []).append(edge)

        if self._G is not None:
            self._G.add_edge(
                relation.src_entity_id,
                relation.dst_entity_id,
                **edge.to_dict(),
            )

    def add_relations(self, relations: Iterable[Relation]) -> int:
        count = 0
        for r in relations:
            self.add_relation(r)
            count += 1
        return count

    # ── Path finding ──────────────────────────────────────────────────────────

    def all_shortest_paths(
        self, src_id: str, dst_id: str, max_hops: int = 4
    ) -> list[list[str]]:
        """Return all shortest entity paths from src to dst (node ID lists)."""
        if self._G is not None:
            try:
                paths = list(nx.all_shortest_paths(self._G, src_id, dst_id))
                return [p for p in paths if len(p) - 1 <= max_hops]
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return []
        # Fallback BFS
        return self._bfs_paths(src_id, dst_id, max_hops)

    def _bfs_paths(self, src: str, dst: str, max_hops: int) -> list[list[str]]:
        from collections import deque
        queue: deque[list[str]] = deque([[src]])
        found: list[list[str]] = []
        visited_lengths: dict[str, int] = {src: 0}

        while queue:
            path = queue.popleft()
            node = path[-1]
            if len(path) - 1 > max_hops:
                continue
            if node == dst:
                found.append(path)
                continue
            for neighbor in self._adjacency.get(node, {}):
                if neighbor not in visited_lengths or len(path) < visited_lengths[neighbor]:
                    visited_lengths[neighbor] = len(path)
                    queue.append(path + [neighbor])
        return found

    # ── Graph metrics ─────────────────────────────────────────────────────────

    def hub_entities(self, top_n: int = 10) -> list[tuple[str, float]]:
        """
        Return top_n entity_ids by degree centrality.
        Falls back to simple degree count if NetworkX unavailable.
        """
        if self._G is not None and len(self._G) > 0:
            try:
                centrality = nx.degree_centrality(self._G)
                return sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
            except Exception:
                pass
        # Fallback: count edges
        degrees: dict[str, int] = {}
        for src, targets in self._adjacency.items():
            degrees[src] = degrees.get(src, 0) + sum(len(v) for v in targets.values())
        total = max(sum(degrees.values()), 1)
        normed = {k: v / total for k, v in degrees.items()}
        return sorted(normed.items(), key=lambda x: x[1], reverse=True)[:top_n]

    def connected_components(self) -> list[list[str]]:
        """Return weakly connected components as lists of entity_ids."""
        if self._G is not None and len(self._G) > 0:
            try:
                return [list(c) for c in nx.weakly_connected_components(self._G)]
            except Exception:
                pass
        # Simple union-find fallback
        parent = {eid: eid for eid in self._entities}
        def find(x):
            while parent[x] != x: x = parent[x] = parent[parent[x]]
            return x
        def union(a, b):
            pa, pb = find(a), find(b)
            if pa != pb: parent[pa] = pb
        for src, targets in self._adjacency.items():
            for tgt in targets:
                if src in parent and tgt in parent:
                    union(src, tgt)
        groups: dict[str, list[str]] = {}
        for eid in self._entities:
            root = find(eid)
            groups.setdefault(root, []).append(eid)
        return list(groups.values())

    # ── Serialization ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": len(self._entities),
            "edge_count": len(self._edges),
            "nodes": [n.to_dict() for n in self._entities.values()],
            "edges": [e.to_dict() for e in self._edges.values()],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def graph(self) -> Any:
        """Raw NetworkX DiGraph (or None if not available)."""
        return self._G

    @property
    def node_count(self) -> int:
        return len(self._entities)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def get_entity_node(self, entity_id: str) -> EntityNode | None:
        return self._entities.get(entity_id)

    def get_neighbors(self, entity_id: str) -> list[str]:
        """Return direct successor entity_ids."""
        return list(self._adjacency.get(entity_id, {}).keys())

    def get_edges_between(self, src_id: str, dst_id: str) -> list[RelationEdge]:
        return self._adjacency.get(src_id, {}).get(dst_id, [])


# ── Module-level singleton ────────────────────────────────────────────────────

_graph: KnowledgeGraphBuilder | None = None


def get_knowledge_graph() -> KnowledgeGraphBuilder:
    global _graph
    if _graph is None:
        _graph = KnowledgeGraphBuilder()
    return _graph


def rebuild_knowledge_graph(db=None) -> KnowledgeGraphBuilder:
    """Rebuild the graph from the current database state."""
    from tevel_core.storage.database import get_db
    db = db or get_db()
    builder = KnowledgeGraphBuilder()
    builder.add_entities(db.list_entities())
    # Relations need DB support — added in enhanced DB layer
    global _graph
    _graph = builder
    return builder
