"""
TEVEL Knowledge Graph Reasoner
================================
Multi-hop inference, contradiction detection via graph polarity analysis,
transitive closure computation, and evidence path ranking.

This module operates on a KnowledgeGraphBuilder instance and provides
higher-order reasoning capabilities that are impossible from pure retrieval.

Key algorithms
--------------
1. Multi-hop inference
   Walk the relation graph to discover implicit A→C relationships
   when A→B and B→C are both documented.

2. Polarity-inversion contradiction detection
   If edge A→B exists with type "inhibits" and also with type "activates",
   those are contradictory. Similarly for claims with opposite polarities.

3. Evidence path ranking
   Given a query (src, dst), rank all found paths by combined confidence.

4. Bottleneck detection
   Find nodes whose removal disconnects the graph — key mechanistic hubs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from tevel_core.graph.builder import KnowledgeGraphBuilder, RelationEdge, EntityNode
from tevel_core.db.models import Claim


# ── Data contracts ────────────────────────────────────────────────────────────

@dataclass
class InferredRelation:
    """
    An inferred relation discovered via multi-hop graph traversal.
    Not stored in the database — returned for synthesis purposes only.
    """
    src_entity_id: str
    dst_entity_id: str
    inferred_type: str
    hop_count: int
    path_entity_ids: list[str]
    path_edges: list[RelationEdge]
    combined_confidence: float

    @property
    def is_direct(self) -> bool:
        return self.hop_count == 1

    def explanation(self, entity_map: dict[str, str]) -> str:
        """Human-readable explanation using entity canonical names."""
        names = [
            entity_map.get(eid, eid[:8]) for eid in self.path_entity_ids
        ]
        return " → ".join(names) + f" (conf={self.combined_confidence:.2f})"


@dataclass
class GraphContradiction:
    """
    A contradiction discovered from the knowledge graph topology.
    Two paths connect the same nodes with semantically opposite relation types.
    """
    entity_a_id: str
    entity_b_id: str
    edge_type_1: str
    edge_type_2: str
    confidence_1: float
    confidence_2: float
    contradiction_type: str   # "polarity_conflict" | "temporal_conflict" | "scope_conflict"
    severity: float           # 0.0 – 1.0

    def summary(self) -> str:
        return (
            f"{self.entity_a_id[:8]}↔{self.entity_b_id[:8]}: "
            f"{self.edge_type_1!r} vs {self.edge_type_2!r} "
            f"(severity={self.severity:.2f})"
        )


@dataclass
class EvidencePath:
    """A ranked path from source to destination entity."""
    path: list[str]           # entity_ids
    edges: list[RelationEdge]
    total_confidence: float
    hop_count: int

    @property
    def min_confidence(self) -> float:
        return min((e.confidence for e in self.edges), default=0.0)

    @property
    def avg_confidence(self) -> float:
        if not self.edges:
            return 0.0
        return sum(e.confidence for e in self.edges) / len(self.edges)


# ── Semantic conflict sets ────────────────────────────────────────────────────
# Pairs of relation types that are semantically opposite.
_CONFLICTING_TYPES: list[frozenset[str]] = [
    frozenset({"activates", "inhibits"}),
    frozenset({"promotes", "suppresses"}),
    frozenset({"upregulates", "downregulates"}),
    frozenset({"increases", "decreases"}),
    frozenset({"causes", "prevents"}),
    frozenset({"positively_regulates", "negatively_regulates"}),
    frozenset({"associated_with_increase", "associated_with_decrease"}),
]


def _are_conflicting(type1: str, type2: str) -> bool:
    """Return True if type1 and type2 are semantically conflicting."""
    t1, t2 = type1.lower(), type2.lower()
    return any(frozenset({t1, t2}) == pair for pair in _CONFLICTING_TYPES)


# ── Reasoner ─────────────────────────────────────────────────────────────────

class KnowledgeGraphReasoner:
    """
    Performs multi-hop inference and contradiction detection over
    a KnowledgeGraphBuilder instance.

    Parameters
    ----------
    graph : KnowledgeGraphBuilder
    max_hops : int
        Maximum edge depth for path traversal (default: 3).
    min_confidence : float
        Minimum per-edge confidence to include in traversal (default: 0.5).
    """

    def __init__(
        self,
        graph: KnowledgeGraphBuilder,
        max_hops: int = 3,
        min_confidence: float = 0.5,
    ) -> None:
        self.graph = graph
        self.max_hops = max_hops
        self.min_confidence = min_confidence

    # ── Multi-hop inference ───────────────────────────────────────────────────

    def multi_hop_inference(
        self,
        src_entity_id: str,
        dst_entity_id: Optional[str] = None,
        max_hops: Optional[int] = None,
    ) -> list[InferredRelation]:
        """
        Traverse the graph from *src_entity_id* up to *max_hops* deep.
        If *dst_entity_id* is given, only return paths reaching it.

        Returns a list of InferredRelation objects sorted by combined_confidence.
        """
        max_hops = max_hops or self.max_hops
        results: list[InferredRelation] = []
        visited: set[str] = {src_entity_id}

        # DFS with path tracking
        stack: list[tuple[str, list[str], list[RelationEdge], float]] = [
            (src_entity_id, [src_entity_id], [], 1.0)
        ]

        while stack:
            current, path, edges, conf = stack.pop()
            depth = len(path) - 1

            if depth > 0 and (dst_entity_id is None or current == dst_entity_id):
                results.append(InferredRelation(
                    src_entity_id=src_entity_id,
                    dst_entity_id=current,
                    inferred_type=self._infer_type(edges),
                    hop_count=depth,
                    path_entity_ids=list(path),
                    path_edges=list(edges),
                    combined_confidence=conf,
                ))

            if depth >= max_hops:
                continue

            for neighbor, neighbor_edges in self.graph._adjacency.get(current, {}).items():
                if neighbor in visited and depth > 0:
                    continue
                for edge in neighbor_edges:
                    if edge.confidence < self.min_confidence:
                        continue
                    new_conf = conf * edge.confidence
                    new_visited = visited | {neighbor}
                    stack.append((
                        neighbor,
                        path + [neighbor],
                        edges + [edge],
                        new_conf,
                    ))

        # Sort by confidence descending
        results.sort(key=lambda r: r.combined_confidence, reverse=True)
        return results

    @staticmethod
    def _infer_type(edges: list[RelationEdge]) -> str:
        """Compound relation type from edge sequence."""
        if not edges:
            return "unknown"
        if len(edges) == 1:
            return edges[0].relation_type
        types = [e.relation_type for e in edges]
        return " → ".join(types)

    # ── Path ranking ──────────────────────────────────────────────────────────

    def ranked_paths(
        self,
        src_entity_id: str,
        dst_entity_id: str,
    ) -> list[EvidencePath]:
        """
        Find all paths from src to dst and rank by geometric mean confidence.
        """
        raw_paths = self.graph.all_shortest_paths(
            src_entity_id, dst_entity_id, max_hops=self.max_hops
        )
        result: list[EvidencePath] = []
        for node_path in raw_paths:
            edges: list[RelationEdge] = []
            valid = True
            for i in range(len(node_path) - 1):
                edge_list = self.graph.get_edges_between(node_path[i], node_path[i + 1])
                if not edge_list:
                    valid = False
                    break
                # Take the highest-confidence edge between these two nodes
                best_edge = max(edge_list, key=lambda e: e.confidence)
                edges.append(best_edge)
            if not valid:
                continue
            # Geometric mean confidence
            log_conf = sum(math.log(max(e.confidence, 1e-9)) for e in edges)
            geo_conf = math.exp(log_conf / max(len(edges), 1))
            result.append(EvidencePath(
                path=node_path,
                edges=edges,
                total_confidence=round(geo_conf, 4),
                hop_count=len(edges),
            ))
        result.sort(key=lambda p: p.total_confidence, reverse=True)
        return result

    # ── Contradiction detection ───────────────────────────────────────────────

    def detect_graph_contradictions(self) -> list[GraphContradiction]:
        """
        Scan all edges for polarity conflicts:
        if A→B exists with type "activates" AND with type "inhibits",
        that is a graph-level contradiction.

        Returns sorted by severity (highest first).
        """
        contradictions: list[GraphContradiction] = []

        for src, targets in self.graph._adjacency.items():
            for dst, edges in targets.items():
                # Collect all relation types on this src→dst edge
                type_groups: dict[str, list[RelationEdge]] = {}
                for edge in edges:
                    type_groups.setdefault(edge.relation_type.lower(), []).append(edge)

                types = list(type_groups.keys())
                for i, t1 in enumerate(types):
                    for t2 in types[i + 1:]:
                        if _are_conflicting(t1, t2):
                            conf1 = max(e.confidence for e in type_groups[t1])
                            conf2 = max(e.confidence for e in type_groups[t2])
                            # Severity: higher when both are high-confidence
                            severity = round(conf1 * conf2, 3)
                            contradictions.append(GraphContradiction(
                                entity_a_id=src,
                                entity_b_id=dst,
                                edge_type_1=t1,
                                edge_type_2=t2,
                                confidence_1=conf1,
                                confidence_2=conf2,
                                contradiction_type="polarity_conflict",
                                severity=severity,
                            ))

        contradictions.sort(key=lambda c: c.severity, reverse=True)
        return contradictions

    # ── Transitive closure ────────────────────────────────────────────────────

    def transitive_closure_pairs(self, relation_type: str) -> list[tuple[str, str, float]]:
        """
        Compute all (src, dst) pairs reachable via *relation_type* edges
        (including transitive hops).

        Returns list of (src_id, dst_id, combined_confidence) tuples.
        """
        result: list[tuple[str, str, float]] = []
        for src in self.graph._entities:
            inferred = self.multi_hop_inference(src_entity_id=src)
            for rel in inferred:
                if relation_type.lower() in rel.inferred_type.lower():
                    result.append((src, rel.dst_entity_id, rel.combined_confidence))
        return result

    # ── Summary ───────────────────────────────────────────────────────────────

    def reasoning_summary(self) -> dict[str, Any]:
        """High-level graph analytics."""
        hubs = self.graph.hub_entities(top_n=5)
        components = self.graph.connected_components()
        contradictions = self.detect_graph_contradictions()
        return {
            "node_count": self.graph.node_count,
            "edge_count": self.graph.edge_count,
            "hub_entities": [
                {"entity_id": eid, "centrality": round(c, 4)}
                for eid, c in hubs
            ],
            "component_count": len(components),
            "largest_component_size": max((len(c) for c in components), default=0),
            "contradiction_count": len(contradictions),
            "top_contradictions": [c.summary() for c in contradictions[:3]],
        }
