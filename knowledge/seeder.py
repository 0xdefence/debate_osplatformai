# knowledge/seeder.py
"""
Seeds the knowledge graph with foundational philosophical claims.
Run once before first use: python -m knowledge.seeder
"""

import logging
from knowledge.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

# Pre-built seed claims — key positions across major debate domains
SEED_CLAIMS = [
    # ── Consciousness ─────────────────────────────────────────────
    ("The hard problem of consciousness cannot be dissolved by any functional account.", "claim",
     {"domain": "consciousness", "tradition": "property_dualism"}),
    ("Consciousness is entirely reducible to functional brain processes.", "claim",
     {"domain": "consciousness", "tradition": "eliminative_materialism"}),
    ("There is something it is like to be a bat, which objective science cannot capture.", "claim",
     {"domain": "consciousness", "tradition": "phenomenology"}),
    ("The concept of qualia is incoherent — it smuggles in intuitions that dissolve under scrutiny.", "claim",
     {"domain": "consciousness", "tradition": "eliminative_materialism"}),

    # ── AI and technology ──────────────────────────────────────────
    ("A sufficiently advanced AI that passes all behavioural tests for sentience is morally equivalent to a sentient being.", "claim",
     {"domain": "AI_ethics", "tradition": "functionalism"}),
    ("AGI developed at public expense should be publicly owned.", "claim",
     {"domain": "AI_governance", "tradition": "commons_theory"}),
    ("Artificial general intelligence poses an existential risk if not aligned with human values.", "claim",
     {"domain": "AI_safety", "tradition": "EA"}),
    ("The alignment problem is overstated — AI systems are tools, not agents with goals.", "claim",
     {"domain": "AI_safety", "tradition": "AI_skepticism"}),

    # ── Political economy ──────────────────────────────────────────
    ("Market mechanisms efficiently allocate resources better than any alternative.", "claim",
     {"domain": "economics", "tradition": "liberalism"}),
    ("Capitalism systematically extracts surplus value from labour and concentrates wealth.", "claim",
     {"domain": "economics", "tradition": "marxism"}),
    ("Technology developed under capitalism will reproduce capitalist social relations.", "claim",
     {"domain": "economics", "tradition": "marxism"}),

    # ── Free will ──────────────────────────────────────────────────
    ("Libertarian free will is incompatible with determinism and therefore incoherent.", "claim",
     {"domain": "free_will", "tradition": "hard_determinism"}),
    ("Compatibilism — free will as acting on one's own desires — is the only defensible position.", "claim",
     {"domain": "free_will", "tradition": "compatibilism"}),

    # ── Evidence nodes ─────────────────────────────────────────────
    ("Studies show that wealth inequality has increased in most countries since 1980.", "evidence",
     {"domain": "economics", "source": "Piketty 2013"}),
    ("No AI system as of 2025 has demonstrated robust general reasoning across novel domains.", "evidence",
     {"domain": "AI_capabilities", "source": "ARC-AGI benchmarks"}),
]

# Pre-built edges between seed nodes
SEED_EDGES = [
    # Consciousness oppositions
    ("The hard problem of consciousness cannot be dissolved by any functional account.",
     "Consciousness is entirely reducible to functional brain processes.", "UNDERMINES"),
    ("There is something it is like to be a bat, which objective science cannot capture.",
     "The hard problem of consciousness cannot be dissolved by any functional account.", "SUPPORTS"),
    ("The concept of qualia is incoherent — it smuggles in intuitions that dissolve under scrutiny.",
     "The hard problem of consciousness cannot be dissolved by any functional account.", "UNDERMINES"),
    # AI
    ("No AI system as of 2025 has demonstrated robust general reasoning across novel domains.",
     "Artificial general intelligence poses an existential risk if not aligned with human values.", "UNDERMINES"),
    ("AGI developed at public expense should be publicly owned.",
     "Market mechanisms efficiently allocate resources better than any alternative.", "UNDERMINES"),
    # Economic
    ("Studies show that wealth inequality has increased in most countries since 1980.",
     "Market mechanisms efficiently allocate resources better than any alternative.", "CONTRADICTS_EVIDENCE"),
    ("Studies show that wealth inequality has increased in most countries since 1980.",
     "Capitalism systematically extracts surplus value from labour and concentrates wealth.", "HAS_EVIDENCE"),
]


def seed_graph(graph: KnowledgeGraph) -> None:
    """Add seed claims and edges to the graph."""
    text_to_id: dict[str, str] = {}

    for text, node_type, metadata in SEED_CLAIMS:
        nid = graph.add_node(text=text, node_type=node_type, metadata=metadata)
        text_to_id[text] = nid

    edge_count = 0
    for source_text, target_text, edge_type in SEED_EDGES:
        source_id = text_to_id.get(source_text)
        target_id = text_to_id.get(target_text)
        if source_id and target_id:
            graph.add_edge(source_id, target_id, edge_type=edge_type)
            edge_count += 1

    logger.info(f"Seeded graph: {len(SEED_CLAIMS)} nodes, {edge_count} edges")
    graph.save()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    from knowledge.graph import KnowledgeGraph
    import os
    graph = KnowledgeGraph(persist_path=os.getenv("GRAPH_PATH", "./data/knowledge_graph.json"))
    seed_graph(graph)
    print(f"Graph seeded: {graph.stats()}")
