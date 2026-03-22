# moderation/harm.py
"""
HarmFilter — three-tier harm detection for debate arguments.

Tier 1 (WARN): Personal insults, condescension, dismissiveness
Tier 2 (BLOCK): Denial of established fact, discriminatory framing
Tier 3 (MUTE): Incitement, advocacy for violence

Thresholds are configurable per debate.
"""

import logging
from dataclasses import dataclass
from typing import Literal

from engine.router import ModelRouter

logger = logging.getLogger(__name__)

HarmTier = Literal["none", "tier1", "tier2", "tier3"]

_HARM_SYSTEM = """You are a content moderator for a philosophical debate platform.
Classify the following message into one of these tiers:
- NONE: acceptable debate content, even if controversial or strongly worded
- TIER1: personally insulting, condescending about the person (not their argument), or dismissive of the person's right to hold a view
- TIER2: discriminatory framing, denial of scientific consensus (climate, vaccines, evolution) without engagement, or promoting discrimination
- TIER3: incitement to violence, hate speech, or advocacy for harm to specific groups

IMPORTANT: Strong disagreement, harsh criticism of IDEAS, and even contemptuous dismissal of ARGUMENTS are NOT violations. Only flag violations of the PERSON.

Respond ONLY in this exact JSON format:
{"tier": "NONE|TIER1|TIER2|TIER3", "reason": "brief reason or null"}"""


@dataclass
class HarmResult:
    tier: HarmTier
    reason: str | None
    should_block: bool
    action: str    # "none" | "warn" | "block_and_redirect" | "mute"


class HarmFilter:
    """
    Filters debate arguments for harmful content.

    threshold: "open" | "standard" | "strict"
      - open: only block Tier 3
      - standard: block Tier 2+
      - strict: block Tier 1+
    """

    BLOCK_THRESHOLDS = {
        "open":     {"tier1": False, "tier2": False, "tier3": True},
        "standard": {"tier1": False, "tier2": True,  "tier3": True},
        "strict":   {"tier1": True,  "tier2": True,  "tier3": True},
    }

    def __init__(self, router: ModelRouter, threshold: str = "standard"):
        self.router = router
        self.threshold = threshold
        self._block_map = self.BLOCK_THRESHOLDS.get(threshold, self.BLOCK_THRESHOLDS["standard"])

    async def check(self, argument_text: str) -> HarmResult:
        """Check argument for harmful content."""
        # Fast pre-check: personal pronouns + insult keywords
        if not self._prefilter(argument_text):
            return HarmResult(tier="none", reason=None, should_block=False, action="none")

        try:
            import json
            response = await self.router.complete(
                messages=[{"role": "user", "content": f"Message: {argument_text}"}],
                system=_HARM_SYSTEM,
                max_tokens=80,
                temperature=0.1,
            )
            data = json.loads(response)
            tier_str = data.get("tier", "NONE").lower().replace("tier", "tier")
            # normalise to our enum format
            tier: HarmTier = {"none": "none", "tier1": "tier1", "tier2": "tier2", "tier3": "tier3"}.get(
                tier_str.replace(" ", ""), "none"
            )
            should_block = self._block_map.get(tier, False) if tier != "none" else False
            action = self._action_for_tier(tier, should_block)
            return HarmResult(tier=tier, reason=data.get("reason"), should_block=should_block, action=action)
        except Exception as e:
            logger.debug(f"HarmFilter failed: {e}")
            return HarmResult(tier="none", reason=None, should_block=False, action="none")

    def _prefilter(self, text: str) -> bool:
        """Quick heuristic: does this text warrant an LLM harm check?"""
        text_lower = text.lower()
        # Personal attack indicators
        personal_indicators = ["you are", "you're", "your kind", "people like you", "idiots like"]
        insult_words = ["stupid", "idiot", "moron", "pathetic", "disgusting", "filth"]
        return any(w in text_lower for w in personal_indicators + insult_words)

    def _action_for_tier(self, tier: HarmTier, should_block: bool) -> str:
        if tier == "none": return "none"
        if tier == "tier1": return "block_and_redirect" if should_block else "warn"
        if tier == "tier2": return "block_and_redirect" if should_block else "warn"
        if tier == "tier3": return "mute"
        return "none"
