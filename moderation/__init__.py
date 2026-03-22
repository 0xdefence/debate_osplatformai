# moderation/__init__.py
"""Moderation module — fallacy detection, harm filtering, and debate facilitation."""

from moderation.fallacies import FallacyDetector, FallacyResult
from moderation.harm import HarmFilter, HarmResult
from moderation.moderator import ModeratorAgent, ModerationDecision, VoteResult

__all__ = [
    "FallacyDetector",
    "FallacyResult",
    "HarmFilter",
    "HarmResult",
    "ModeratorAgent",
    "ModerationDecision",
    "VoteResult",
]
