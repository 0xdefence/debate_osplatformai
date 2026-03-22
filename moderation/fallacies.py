# moderation/fallacies.py
"""
FallacyDetector — identifies logical fallacies in debate arguments.

Covers ~20 common fallacies. Detection is LLM-based with a lightweight
rule-based pre-filter to reduce API calls.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from engine.router import ModelRouter

logger = logging.getLogger(__name__)

# Taxonomy of fallacies with plain-English descriptions for the correction prompt
FALLACY_TAXONOMY = {
    "ad_hominem": "Attacking the person making the argument rather than the argument itself.",
    "straw_man": "Misrepresenting an opponent's position to make it easier to attack.",
    "appeal_to_authority": "Claiming something is true because an authority figure said so, without evidence.",
    "false_dichotomy": "Presenting only two options when more exist.",
    "slippery_slope": "Assuming one event will inevitably lead to a chain of negative consequences without justification.",
    "circular_reasoning": "Using the conclusion as a premise in the argument.",
    "hasty_generalisation": "Drawing a broad conclusion from insufficient or unrepresentative evidence.",
    "appeal_to_emotion": "Using emotional manipulation instead of logical reasoning.",
    "tu_quoque": "Deflecting criticism by pointing to the opponent's own failings.",
    "appeal_to_nature": "Claiming something is good or right because it is natural.",
    "burden_of_proof_reversal": "Demanding the opponent disprove a claim without providing evidence for it.",
    "equivocation": "Using a word with multiple meanings ambiguously to shift the argument.",
    "no_true_scotsman": "Dismissing counterexamples by redefining terms.",
    "false_cause": "Assuming causation from correlation.",
    "loaded_question": "Asking a question that presupposes a disputed assumption.",
    "appeal_to_ignorance": "Claiming something is true because it hasn't been proven false.",
    "genetic_fallacy": "Dismissing an argument based on its origin rather than its content.",
    "bandwagon": "Claiming something is right because many people believe it.",
    "composition_division": "Assuming what's true of parts is true of the whole (or vice versa).",
    "red_herring": "Introducing irrelevant information to distract from the main argument.",
}

# Keywords that trigger the LLM check (pre-filter to reduce API calls)
PREFILTER_KEYWORDS = [
    "you are", "you're just", "obviously", "everyone knows", "by definition",
    "always leads to", "naturally", "of course", "proven by", "cannot be denied",
    "clearly you", "your kind", "people like you", "that's what they all say",
]

_DETECTION_SYSTEM = f"""You are a logical fallacy detector for a philosophical debate.
Analyse the argument and determine if it contains a logical fallacy from this list:
{', '.join(FALLACY_TAXONOMY.keys())}

Respond ONLY in this exact JSON format:
{{"detected": true/false, "fallacy": "fallacy_name_or_null", "explanation": "brief explanation or null"}}

Be conservative — only flag clear, unambiguous fallacies. Vigorous argument and strong rhetoric are NOT fallacies."""


@dataclass
class FallacyResult:
    detected: bool
    fallacy: Optional[str]
    explanation: Optional[str]
    correction_prompt: Optional[str]


class FallacyDetector:
    """
    Detects logical fallacies in debate arguments.

    Uses a two-stage approach:
    1. Fast keyword pre-filter (no API call)
    2. LLM-based detection (only when pre-filter triggers)
    """

    def __init__(self, router: ModelRouter, sensitivity: float = 0.7):
        self.router = router
        self.sensitivity = sensitivity   # 0–1: higher = stricter

    async def check(self, argument_text: str, context: str = "") -> FallacyResult:
        """
        Check an argument for logical fallacies.
        Returns a FallacyResult with detected=False if no fallacy found.
        """
        # Stage 1: quick keyword pre-filter
        text_lower = argument_text.lower()
        prefilter_triggered = any(kw in text_lower for kw in PREFILTER_KEYWORDS)

        if not prefilter_triggered and len(argument_text) < 80:
            # Short arguments with no trigger keywords — skip LLM check
            return FallacyResult(detected=False, fallacy=None, explanation=None, correction_prompt=None)

        # Stage 2: LLM detection
        try:
            import json
            user_msg = f"Argument: {argument_text}"
            if context:
                user_msg += f"\nContext: {context}"

            response = await self.router.complete(
                messages=[{"role": "user", "content": user_msg}],
                system=_DETECTION_SYSTEM,
                max_tokens=120,
                temperature=0.1,
            )
            data = json.loads(response)
            if data.get("detected"):
                fallacy_key = data.get("fallacy", "")
                description = FALLACY_TAXONOMY.get(fallacy_key, "a logical error")
                correction = self._build_correction(fallacy_key, description)
                return FallacyResult(
                    detected=True,
                    fallacy=fallacy_key,
                    explanation=data.get("explanation"),
                    correction_prompt=correction,
                )
            return FallacyResult(detected=False, fallacy=None, explanation=None, correction_prompt=None)
        except Exception as e:
            logger.debug(f"FallacyDetector failed: {e}")
            return FallacyResult(detected=False, fallacy=None, explanation=None, correction_prompt=None)

    def _build_correction(self, fallacy_key: str, description: str) -> str:
        return (
            f"Your argument may contain a {fallacy_key.replace('_', ' ')}: {description} "
            f"Please rephrase your argument without this pattern, focusing on the logical content."
        )
