# tests/test_moderator.py
import pytest
from unittest.mock import AsyncMock, MagicMock

from moderation.moderator import ModeratorAgent
from moderation.fallacies import FallacyDetector
from moderation.harm import HarmFilter
from engine.agent import ArgumentResponse
from engine.router import ModelRouter


@pytest.fixture
def mock_router():
    router = MagicMock(spec=ModelRouter)
    router.complete = AsyncMock(return_value='{"detected": false, "fallacy": null, "explanation": null}')
    return router


@pytest.fixture
def moderator(mock_router):
    return ModeratorAgent(mock_router)


@pytest.mark.asyncio
async def test_clean_argument_approved(moderator):
    """A clean argument passes moderation unchanged."""
    arg = ArgumentResponse(
        target="all",
        argument="The hard problem of consciousness is a genuine explanatory gap.",
        type="opening",
        confidence=0.9,
    )
    decision = await moderator.moderate_message(arg, "chalmers", [])
    assert decision.approved is True


@pytest.mark.asyncio
async def test_muted_agent_blocked(mock_router):
    """Muted agent's messages are blocked for the mute duration."""
    moderator = ModeratorAgent(mock_router)
    moderator._agent_status["dennett"] = {"muted_turns": 2, "warnings": 1}

    arg = ArgumentResponse(target="all", argument="Test.", type="opening", confidence=0.9)
    decision = await moderator.moderate_message(arg, "dennett", [])
    assert decision.approved is False
    assert decision.agent_muted is True
    # Mute count should decrease
    assert moderator._agent_status["dennett"]["muted_turns"] == 1


@pytest.mark.asyncio
async def test_fallacy_detector_detects_ad_hominem(mock_router):
    """FallacyDetector identifies ad hominem attacks."""
    mock_router.complete = AsyncMock(return_value=
        '{"detected": true, "fallacy": "ad_hominem", "explanation": "Attacking the person, not the argument"}')
    detector = FallacyDetector(mock_router)
    result = await detector.check(
        "You are just a corporate shill who doesn't care about real people's suffering."
    )
    assert result.detected is True
    assert result.fallacy == "ad_hominem"
    assert result.correction_prompt is not None


@pytest.mark.asyncio
async def test_harm_filter_tier3_mutes(mock_router):
    """Tier 3 harm triggers a mute action."""
    mock_router.complete = AsyncMock(return_value=
        '{"tier": "TIER3", "reason": "incitement"}')
    harm_filter = HarmFilter(mock_router, threshold="standard")
    result = await harm_filter.check("Test incitement text you are bad")
    assert result.tier == "tier3"
    assert result.action == "mute"
    assert result.should_block is True


@pytest.mark.asyncio
async def test_harm_filter_open_mode_allows_tier2(mock_router):
    """In 'open' mode, Tier 2 content is warned but not blocked."""
    mock_router.complete = AsyncMock(return_value=
        '{"tier": "TIER2", "reason": "discriminatory framing"}')
    harm_filter = HarmFilter(mock_router, threshold="open")
    result = await harm_filter.check("Test text you are problematic")
    assert result.tier == "tier2"
    assert result.should_block is False
