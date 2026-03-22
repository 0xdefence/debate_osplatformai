# knowledge/parser.py
"""
ArgumentParser — extracts claim structure from agent argument text.

Produces:
- Primary claim (what the agent is asserting)
- Target claim (what they're responding to, if any)
- Edge type (SUPPORTS / UNDERMINES / QUESTIONS)
- New evidence nodes to add to the graph
"""

import logging
from dataclasses import dataclass, field
from typing import Literal

from engine.router import ModelRouter, RouterError

logger = logging.getLogger(__name__)


@dataclass
class ParsedArgument:
    primary_claim: str
    edge_type: Literal["SUPPORTS", "UNDERMINES", "QUESTIONS", "PRESUPPOSES", "IS_ANALOGY_OF"]
    target_text: str | None
    evidence: list[str] = field(default_factory=list)


_PARSER_SYSTEM = """You are an argument parser for a philosophical debate system.
Given an argument, extract:
1. The primary claim being made (one sentence)
2. The edge type: SUPPORTS (argument supports target), UNDERMINES (argument challenges target), QUESTIONS (asks a question about target), PRESUPPOSES (relies on target), IS_ANALOGY_OF (uses analogy)
3. Any specific evidence cited

Respond ONLY in this exact JSON format:
{"primary_claim": "...", "edge_type": "SUPPORTS|UNDERMINES|QUESTIONS|PRESUPPOSES|IS_ANALOGY_OF", "evidence": ["..."]}"""


class ArgumentParser:
    """
    Parses agent arguments into structured claim nodes for the knowledge graph.
    Falls back to treating the whole argument as a single claim on failure.
    """

    def __init__(self, router: ModelRouter):
        self.router = router

    async def parse(self, argument_text: str, target_text: str | None = None) -> ParsedArgument:
        prompt = f"Argument: {argument_text}"
        if target_text:
            prompt += f"\nThis argument is responding to: {target_text}"

        try:
            import json
            response = await self.router.complete(
                messages=[{"role": "user", "content": prompt}],
                system=_PARSER_SYSTEM,
                max_tokens=150,
                temperature=0.2,
            )
            data = json.loads(response)
            return ParsedArgument(
                primary_claim=data.get("primary_claim", argument_text[:200]),
                edge_type=data.get("edge_type", "UNDERMINES"),
                target_text=target_text,
                evidence=data.get("evidence", []),
            )
        except Exception as e:
            logger.debug(f"ArgumentParser fallback: {e}")
            return ParsedArgument(
                primary_claim=argument_text[:200],
                edge_type="UNDERMINES" if target_text else "SUPPORTS",
                target_text=target_text,
                evidence=[],
            )
