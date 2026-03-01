"""Graph API router — knowledge graph query and export."""
from __future__ import annotations
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from tevel_core.graph.builder import rebuild_knowledge_graph
from tevel_core.graph.reasoner import KnowledgeGraphReasoner

router = APIRouter()


@router.get("/summary", summary="Knowledge graph summary")
def graph_summary():
    """Return overall graph statistics."""
    g = rebuild_knowledge_graph()
    r = KnowledgeGraphReasoner(g)
    return r.reasoning_summary()


@router.get("/nodes", summary="List graph nodes (entities)")
def list_nodes(limit: int = 50):
    """List entity nodes in the knowledge graph."""
    g = rebuild_knowledge_graph()
    nodes = list(g._entities.values())[:limit]
    return [n.to_dict() for n in nodes]


@router.get("/paths", summary="Find paths between two entities")
def find_paths(src: str, dst: str, max_hops: int = 3):
    """Find all shortest paths between two entity canonical names."""
    from tevel_core.storage.database import get_db
    db = get_db()
    entities = db.list_entities()
    name_to_id = {e.canonical_name.lower(): e.entity_id for e in entities}

    src_id = name_to_id.get(src.lower())
    dst_id = name_to_id.get(dst.lower())

    if not src_id:
        raise HTTPException(404, f"Entity not found: {src!r}")
    if not dst_id:
        raise HTTPException(404, f"Entity not found: {dst!r}")

    g = rebuild_knowledge_graph(db=db)
    r = KnowledgeGraphReasoner(g, max_hops=max_hops)
    paths = r.ranked_paths(src_id, dst_id)
    return [
        {
            "path": p.path,
            "hop_count": p.hop_count,
            "total_confidence": p.total_confidence,
            "edges": [e.to_dict() for e in p.edges],
        }
        for p in paths[:10]
    ]


@router.get("/contradictions", summary="Graph-level contradiction detection")
def detect_contradictions():
    """Detect polarity conflicts in the knowledge graph."""
    g = rebuild_knowledge_graph()
    r = KnowledgeGraphReasoner(g)
    return [
        {
            "entity_a": c.entity_a_id,
            "entity_b": c.entity_b_id,
            "type_1": c.edge_type_1,
            "type_2": c.edge_type_2,
            "severity": c.severity,
            "contradiction_type": c.contradiction_type,
        }
        for c in r.detect_graph_contradictions()[:20]
    ]


@router.get("/export", summary="Export full graph as JSON")
def export_graph():
    """Export the entire knowledge graph as a JSON document."""
    g = rebuild_knowledge_graph()
    return g.to_dict()


@router.get("/hubs", summary="Top hub entities by degree centrality")
def hub_entities(top_n: int = 10):
    """Return the most connected entities in the knowledge graph."""
    g = rebuild_knowledge_graph()
    hubs = g.hub_entities(top_n=top_n)
    return [{"entity_id": eid, "centrality": round(c, 4)} for eid, c in hubs]
