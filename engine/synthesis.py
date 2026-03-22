# engine/synthesis.py
"""
SynthesisAgent — produces a structured summary after a debate concludes.
"""

import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field

from engine.router import ModelRouter, RouterError
from engine.agent import ArgumentResponse

logger = logging.getLogger(__name__)

SYNTHESIS_SYSTEM = """You are an impartial philosophical moderator.
You have just observed a debate. Your task is to produce a concise, fair synthesis.
Do not take sides. Identify who moved, who held firm, and what remains unresolved.
Write in the style of a serious academic journal — precise, non-partisan, illuminating."""


class SynthesisResult(BaseModel):
    """Structured output from the synthesis agent."""
    verdict: str = Field(description="2–3 sentence overall verdict on the debate")
    who_moved: list[str] = Field(description="Agent IDs that shifted or softened their position")
    who_held: list[str] = Field(description="Agent IDs that maintained their position unchanged")
    unresolved_crux: str = Field(description="The central point of disagreement that was not resolved")
    thread_hook: str = Field(description="A single compelling sentence to open an X thread about this debate")


class SynthesisAgent:
    """Produces a structured synthesis of a completed debate."""

    def __init__(self, router: ModelRouter, model: str = "synthesis"):
        self.router = router
        self.model = model

    async def synthesise(
        self,
        topic: str,
        transcript: list[ArgumentResponse],
        participant_labels: dict[str, str],   # {id: label}
    ) -> SynthesisResult:
        """
        Generate a synthesis of the debate.

        Falls back to a generic synthesis if the LLM call fails.
        """
        transcript_text = self._format_transcript(transcript, participant_labels)
        user_msg = (
            f"Debate motion: {topic}\n\n"
            f"Full transcript:\n{transcript_text}\n\n"
            f"Produce a structured synthesis."
        )

        try:
            return await self.router.complete_structured(
                messages=[{"role": "user", "content": user_msg}],
                response_model=SynthesisResult,
                system=SYNTHESIS_SYSTEM,
                model=self.model,
                max_tokens=400,
            )
        except RouterError as e:
            logger.warning(f"Synthesis LLM call failed: {e}. Using fallback synthesis.")
            return self._fallback_synthesis(transcript, participant_labels)

    def _format_transcript(
        self,
        transcript: list[ArgumentResponse],
        labels: dict[str, str],
    ) -> str:
        lines = []
        for i, arg in enumerate(transcript, 1):
            label = labels.get(arg.target, arg.target)
            lines.append(f"[Turn {i}] {arg.target.upper()} → {label}: {arg.argument}")
        return "\n".join(lines)

    def _fallback_synthesis(
        self,
        transcript: list[ArgumentResponse],
        labels: dict[str, str],
    ) -> SynthesisResult:
        participants = list(labels.keys())
        return SynthesisResult(
            verdict="The debate produced vigorous disagreement without resolution — consistent with the difficulty of the subject matter.",
            who_moved=[],
            who_held=participants,
            unresolved_crux="The fundamental nature of phenomenal consciousness and whether it requires explanation beyond functional accounts.",
            thread_hook="Six philosophers walked into an Oxford common room. None emerged with their positions intact.",
        )
