# knowledge/retriever.py
"""
GraphRAGRetriever — formats knowledge graph context for agent prompts.

Called before each agent turn to ground the response in the knowledge graph.
"""

import logging
from dataclasses import dataclass

from knowledge.graph import KnowledgeGraph, GraphNode

logger = logging.getLogger(__name__)


@dataclass
class RetrievedContext:
    """Structured context retrieved for a single agent turn."""
    nearby_claims: list[str]         # text of semantically close claim nodes
    known_objections: list[str]      # text of UNDERMINES neighbours
    supporting_evidence: list[str]   # text of HAS_EVIDENCE neighbours
    prior_debate_args: list[str]     # text of debate_argument nodes on this topic
    context_summary: str             # formatted string for prompt injection


class GraphRAGRetriever:
    """
    Retrieves context from the knowledge graph for agent turns.

    Usage:
        retriever = GraphRAGRetriever(graph)
        context = retriever.retrieve(
            query_text="AGI should be commonly owned",
            agent_id="valentina_cruz",
        )
        # Inject context.context_summary into agent system prompt
    """

    def __init__(self, graph: KnowledgeGraph, top_k: int = 5):
        self.graph = graph
        self.top_k = top_k

    def retrieve(self, query_text: str, agent_id: str | None = None) -> RetrievedContext:
        """Retrieve relevant context for a given query."""

        # 1. Semantic search over claim nodes
        nearby = self.graph.semantic_search(
            query_text, top_k=self.top_k, node_types=["claim"]
        )
        nearby_claims = [n.text for n, _ in nearby if _ > 0.15]

        # 2. Get objections to the nearest claim
        known_objections = []
        if nearby:
            top_node_id = nearby[0][0].id
            obj_nodes = self.graph.get_objections(top_node_id)
            known_objections = [n.text for n in obj_nodes[:3]]

        # 3. Get supporting evidence for the nearest claim
        supporting_evidence = []
        if nearby:
            ev_nodes = self.graph.get_supporting_evidence(nearby[0][0].id)
            supporting_evidence = [n.text for n in ev_nodes[:3]]

        # 4. Prior debate arguments on this topic (from debate history)
        prior_debate = self.graph.semantic_search(
            query_text, top_k=3, node_types=["debate_argument"]
        )
        prior_args = [n.text for n, score in prior_debate if score > 0.4]

        # 5. Format context summary
        summary = self._format_summary(nearby_claims, known_objections, supporting_evidence, prior_args)

        return RetrievedContext(
            nearby_claims=nearby_claims,
            known_objections=known_objections,
            supporting_evidence=supporting_evidence,
            prior_debate_args=prior_args,
            context_summary=summary,
        )

    def _format_summary(
        self,
        nearby: list[str],
        objections: list[str],
        evidence: list[str],
        prior: list[str],
    ) -> str:
        lines = []
        if nearby:
            lines.append("Related claims in the knowledge base:")
            for c in nearby[:3]:
                lines.append(f"  • {c[:120]}")
        if objections:
            lines.append("Known objections to this line of argument:")
            for o in objections[:2]:
                lines.append(f"  ✗ {o[:120]}")
        if evidence:
            lines.append("Relevant evidence:")
            for e in evidence[:2]:
                lines.append(f"  ~ {e[:120]}")
        if prior:
            lines.append("This argument has appeared in prior debates:")
            for p in prior[:2]:
                lines.append(f"  ↩ {p[:120]}")
        return "\n".join(lines) if lines else ""


# ── Post-turn graph update ─────────────────────────────────────────────────

def update_graph_from_argument(
    graph: KnowledgeGraph,
    argument_text: str,
    debate_id: str,
    agent_id: str,
    parent_claim_ids: list[str],
    edge_type: str = "DERIVED_FROM",
) -> str:
    """
    After an agent produces an argument, add it to the graph as a
    debate_argument node and link it to its conceptual ancestors.
    Returns the new node ID.
    """
    node_id = graph.add_node(
        text=argument_text,
        node_type="debate_argument",
        metadata={"debate_id": debate_id, "agent_id": agent_id},
    )
    for parent_id in parent_claim_ids:
        graph.add_edge(node_id, parent_id, edge_type=edge_type)

    return node_id
