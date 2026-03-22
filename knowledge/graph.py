# knowledge/graph.py
"""
KnowledgeGraph — the persistent argument graph for PhilosophySwarm.

Dev mode: NetworkX in-memory graph (fast, no DB needed)
Prod mode: Neo4j via the neo4j Python driver

Node types:
  - claim: a philosophical or empirical claim
  - evidence: a study, historical fact, or data point
  - debate_argument: an argument made in a specific debate
  - agent: a debate participant (cross-references engine/agent.py)

Edge types:
  SUPPORTS, UNDERMINES, PRESUPPOSES, IS_ANALOGY_OF,
  HAS_EVIDENCE, CONTRADICTS_EVIDENCE, DERIVED_FROM, MADE_BY,
  CONCEDED_BY, CHALLENGED_BY
"""

import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import networkx as nx

from knowledge.embedder import get_embedder

logger = logging.getLogger(__name__)

NodeType = Literal["claim", "evidence", "debate_argument", "agent"]
EdgeType = Literal[
    "SUPPORTS", "UNDERMINES", "PRESUPPOSES", "IS_ANALOGY_OF",
    "HAS_EVIDENCE", "CONTRADICTS_EVIDENCE", "DERIVED_FROM",
    "MADE_BY", "CONCEDED_BY", "CHALLENGED_BY"
]


@dataclass
class GraphNode:
    id: str
    type: NodeType
    text: str
    embedding: np.ndarray = field(repr=False)
    metadata: dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    source_id: str
    target_id: str
    type: EdgeType
    weight: float = 1.0
    metadata: dict = field(default_factory=dict)


class KnowledgeGraph:
    """
    In-memory knowledge graph using NetworkX.
    Supports semantic nearest-neighbour search over node embeddings.

    For production, subclass and override _persist / _load with Neo4j calls.
    """

    def __init__(self, persist_path: str | None = None):
        self._graph = nx.DiGraph()
        self._nodes: dict[str, GraphNode] = {}
        self._embedder = get_embedder()
        self._persist_path = persist_path
        if persist_path and os.path.exists(persist_path):
            self._load(persist_path)
        logger.info(f"KnowledgeGraph initialised: {len(self._nodes)} nodes")

    # ── Node operations ───────────────────────────────────────────────────────

    def add_node(
        self,
        text: str,
        node_type: NodeType,
        metadata: dict | None = None,
        node_id: str | None = None,
    ) -> str:
        """Add a node to the graph. Returns the node ID."""
        node_id = node_id or str(uuid.uuid4())[:12]
        embedding = self._embedder.embed(text)
        node = GraphNode(
            id=node_id,
            type=node_type,
            text=text,
            embedding=embedding,
            metadata=metadata or {},
        )
        self._nodes[node_id] = node
        self._graph.add_node(node_id, **{"type": node_type, "text": text[:100]})
        logger.debug(f"Added node: {node_id} ({node_type})")
        return node_id

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        weight: float = 1.0,
        metadata: dict | None = None,
    ) -> None:
        """Add a directed edge between two nodes."""
        if source_id not in self._nodes or target_id not in self._nodes:
            logger.warning(f"Edge skipped: missing node(s) {source_id} → {target_id}")
            return
        self._graph.add_edge(
            source_id, target_id,
            type=edge_type, weight=weight,
            **(metadata or {})
        )

    # ── Query operations ──────────────────────────────────────────────────────

    def semantic_search(
        self,
        query_text: str,
        top_k: int = 8,
        node_types: list[NodeType] | None = None,
    ) -> list[tuple[GraphNode, float]]:
        """
        Find nodes semantically similar to query_text.
        Returns [(node, similarity_score)] sorted by score descending.
        """
        if not self._nodes:
            return []

        query_emb = self._embedder.embed(query_text)
        results = []

        for node in self._nodes.values():
            if node_types and node.type not in node_types:
                continue
            sim = self._embedder.similarity(query_emb, node.embedding)
            results.append((node, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def get_neighbours(
        self,
        node_id: str,
        edge_types: list[EdgeType] | None = None,
        direction: Literal["out", "in", "both"] = "both",
        max_hops: int = 1,
    ) -> list[GraphNode]:
        """
        Get neighbouring nodes, optionally filtered by edge type.
        """
        if node_id not in self._graph:
            return []

        visited = {node_id}
        current_level = {node_id}
        result_ids = set()

        for _ in range(max_hops):
            next_level = set()
            for nid in current_level:
                if direction in ("out", "both"):
                    for _, target, data in self._graph.out_edges(nid, data=True):
                        if edge_types is None or data.get("type") in edge_types:
                            if target not in visited:
                                next_level.add(target)
                                result_ids.add(target)
                if direction in ("in", "both"):
                    for source, _, data in self._graph.in_edges(nid, data=True):
                        if edge_types is None or data.get("type") in edge_types:
                            if source not in visited:
                                next_level.add(source)
                                result_ids.add(source)
            visited |= next_level
            current_level = next_level

        return [self._nodes[nid] for nid in result_ids if nid in self._nodes]

    def get_objections(self, node_id: str) -> list[GraphNode]:
        """Find all nodes that UNDERMINE the given node."""
        return self.get_neighbours(node_id, edge_types=["UNDERMINES"], direction="in")

    def get_supporting_evidence(self, node_id: str) -> list[GraphNode]:
        """Find all evidence nodes that support the given node."""
        return self.get_neighbours(node_id, edge_types=["HAS_EVIDENCE"], direction="out")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        if self._persist_path:
            self._persist(self._persist_path)

    def _persist(self, path: str) -> None:
        data = {
            "nodes": [
                {
                    "id": n.id, "type": n.type, "text": n.text,
                    "embedding": n.embedding.tolist(), "metadata": n.metadata,
                }
                for n in self._nodes.values()
            ],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in self._graph.edges(data=True)
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f)
        logger.info(f"Graph saved: {len(self._nodes)} nodes, {self._graph.number_of_edges()} edges → {path}")

    def _load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        for n in data.get("nodes", []):
            node = GraphNode(
                id=n["id"], type=n["type"], text=n["text"],
                embedding=np.array(n["embedding"], dtype=np.float32),
                metadata=n.get("metadata", {}),
            )
            self._nodes[n["id"]] = node
            self._graph.add_node(n["id"], type=n["type"], text=n["text"][:100])
        for e in data.get("edges", []):
            self._graph.add_edge(e["source"], e["target"],
                                 type=e.get("type", "SUPPORTS"), weight=e.get("weight", 1.0))
        logger.info(f"Graph loaded: {len(self._nodes)} nodes from {path}")

    def stats(self) -> dict:
        type_counts = {}
        for n in self._nodes.values():
            type_counts[n.type] = type_counts.get(n.type, 0) + 1
        return {
            "total_nodes": len(self._nodes),
            "total_edges": self._graph.number_of_edges(),
            "by_type": type_counts,
        }
