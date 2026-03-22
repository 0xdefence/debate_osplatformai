# engine/agent.py
"""
PhilosopherAgent — a stateful philosophical debater loaded from YAML.
"""

import logging
import random
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from engine.constants import AGENTS_DIR, ARG_OPENING, ARG_REBUTTAL
from engine.router import ModelRouter, RouterError

logger = logging.getLogger(__name__)


# ── Response schema ──────────────────────────────────────────────────────────

class ArgumentResponse(BaseModel):
    """Structured output from a philosopher agent."""
    target: str = Field(description="ID of the philosopher this argument is directed at, or 'all' for opening")
    argument: str = Field(description="The actual philosophical argument, 2-3 sentences max")
    type: Literal["opening", "rebuttal", "support", "question"] = Field(
        description="Type of speech act"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Agent's confidence in this position (0=deeply uncertain, 1=certain)"
    )


# ── Agent ────────────────────────────────────────────────────────────────────

@dataclass
class PhilosopherAgent:
    """
    A philosopher agent loaded from a YAML persona file.

    Maintains belief state (concessions) across a debate session.
    Resets concessions between debates.
    """

    # Loaded from YAML
    id: str
    label: str
    school: str
    preferred_model: str | None
    max_tokens: int
    color_hex: str
    axioms: list[str]
    fallback_quotes: list[str]
    concession_threshold: float
    rhetorical_style: str
    system_prompt_template: str

    # Runtime state
    router: ModelRouter = field(repr=False)
    concessions: list[str] = field(default_factory=list)
    turn_history: list[ArgumentResponse] = field(default_factory=list)

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, yaml_path: Path, router: ModelRouter) -> "PhilosopherAgent":
        """Load a PhilosopherAgent from a YAML persona file."""
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        return cls(
            id=data["id"],
            label=data["label"],
            school=data["school"],
            preferred_model=data.get("preferred_model"),
            max_tokens=data.get("max_tokens", 180),
            color_hex=data.get("color_hex", "#888888"),
            axioms=data["axioms"],
            fallback_quotes=data["fallback_quotes"],
            concession_threshold=data.get("concession_threshold", 0.75),
            rhetorical_style=data["rhetorical_style"],
            system_prompt_template=data["system_prompt"],
            router=router,
        )

    # ── System prompt ─────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        axioms_text = "\n".join(f"  • {a}" for a in self.axioms)

        if self.concessions:
            concessions_text = (
                "Things you have previously acknowledged as partially valid:\n"
                + "\n".join(f"  • {c}" for c in self.concessions)
            )
        else:
            concessions_text = "You have not yet conceded any points in this debate."

        return self.system_prompt_template.format(
            axioms=axioms_text,
            concessions=concessions_text,
            rhetorical_style=self.rhetorical_style,
            max_tokens=self.max_tokens,
        )

    # ── Core method ───────────────────────────────────────────────────────────

    async def respond(
        self,
        topic: str,
        history: list[ArgumentResponse],
        target: str = "all",
        turn_type: str = ARG_OPENING,
        extra_context: str = "",
    ) -> ArgumentResponse:
        """
        Generate a response to the current debate state.

        Args:
            topic: The debate motion text
            history: All arguments produced so far in this debate
            target: ID of agent to address, or 'all' for opening
            turn_type: 'opening', 'rebuttal', 'support', 'question'
            extra_context: Optional additional context (e.g. from GraphRAG)

        Returns:
            ArgumentResponse (may use fallback quote if LLM call fails)
        """
        system = self._build_system_prompt()
        user_message = self._build_user_message(topic, history, target, turn_type, extra_context)

        try:
            # Try structured output first
            response = await self.router.complete_structured(
                messages=[{"role": "user", "content": user_message}],
                response_model=ArgumentResponse,
                system=system,
                model=self.preferred_model,
                max_tokens=self.max_tokens,
            )
            self.turn_history.append(response)
            return response

        except RouterError as e:
            logger.warning(f"[{self.id}] Structured call failed: {e}. Using fallback.")
            # Try plain completion
            try:
                text = await self.router.complete(
                    messages=[{"role": "user", "content": user_message}],
                    system=system,
                    model=self.preferred_model,
                    max_tokens=self.max_tokens,
                )
                response = ArgumentResponse(
                    target=target,
                    argument=text,
                    type=turn_type,
                    confidence=0.8,
                )
                self.turn_history.append(response)
                return response

            except RouterError:
                logger.error(f"[{self.id}] Plain call also failed. Using hardcoded fallback.")
                return self._fallback_response(target, turn_type)

    def _build_user_message(
        self,
        topic: str,
        history: list[ArgumentResponse],
        target: str,
        turn_type: str,
        extra_context: str = "",
    ) -> str:
        base = ""
        if turn_type == ARG_OPENING or not history:
            base = (
                f"The motion under debate: {topic}\n\n"
                f"Present your opening position. Be direct and establish your core claim immediately."
            )
        else:
            # Find the most recent argument by the target agent
            target_args = [h for h in history if h.target != self.id and turn_type == ARG_REBUTTAL]
            if target_args:
                last = target_args[-1]
                base = (
                    f"The debate motion: {topic}\n\n"
                    f"{target} argued: \"{last.argument}\"\n\n"
                    f"Respond directly to this argument. Name your target. Be specific."
                )
            else:
                # General continuation
                recent = history[-2:] if len(history) >= 2 else history
                history_text = "\n".join(
                    f"{h.target} ({h.type}): \"{h.argument}\"" for h in recent
                )
                base = (
                    f"The debate motion: {topic}\n\n"
                    f"Recent exchange:\n{history_text}\n\n"
                    f"Continue the debate. Engage with what has been said."
                )

        if extra_context:
            base += f"\n\n[Knowledge graph context]\n{extra_context}"

        return base

    def _fallback_response(self, target: str, turn_type: str) -> ArgumentResponse:
        return ArgumentResponse(
            target=target,
            argument=random.choice(self.fallback_quotes),
            type=turn_type,
            confidence=0.7,
        )

    # ── Belief memory ─────────────────────────────────────────────────────────

    def add_concession(self, point: str) -> None:
        """Record that this agent has conceded a point."""
        if point not in self.concessions:
            self.concessions.append(point)
            logger.info(f"[{self.id}] Conceded: {point[:60]}...")

    def reset_session(self) -> None:
        """Reset turn-level state between debates. Concessions persist."""
        self.turn_history = []

    def full_reset(self) -> None:
        """Full reset including long-term concessions (use with care)."""
        self.concessions = []
        self.turn_history = []
