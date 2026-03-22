# tests/test_agent.py
import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from pathlib import Path

from engine.agent import PhilosopherAgent, ArgumentResponse
from engine.router import ModelRouter
from engine.constants import AGENTS_DIR


@pytest.fixture
def mock_router():
    router = MagicMock(spec=ModelRouter)
    router.complete_structured = AsyncMock(return_value=ArgumentResponse(
        target="all",
        argument="Consciousness is what the brain does, nothing more.",
        type="opening",
        confidence=0.95,
    ))
    return router


@pytest.fixture
def dennett(mock_router):
    yaml_path = AGENTS_DIR / "dennett.yaml"
    if not yaml_path.exists():
        pytest.skip("Agent YAML files not yet created — run Phase 2 setup first")
    return PhilosopherAgent.from_yaml(yaml_path, mock_router)


@pytest.mark.asyncio
async def test_agent_opening_response(dennett, mock_router):
    """Agent produces an opening ArgumentResponse."""
    response = await dennett.respond(
        topic="Is consciousness irreducible?",
        history=[],
        target="all",
        turn_type="opening",
    )
    assert isinstance(response, ArgumentResponse)
    assert response.type == "opening"
    assert len(response.argument) > 10


@pytest.mark.asyncio
async def test_agent_uses_fallback_on_router_error(dennett):
    """Agent uses fallback quote if both LLM calls fail."""
    from engine.router import RouterError
    dennett.router.complete_structured = AsyncMock(side_effect=RouterError("test"))
    dennett.router.complete = AsyncMock(side_effect=RouterError("test"))

    response = await dennett.respond(
        topic="Is consciousness irreducible?",
        history=[],
    )
    assert response.argument in dennett.fallback_quotes


def test_agent_concession_tracking(dennett):
    """Concessions are tracked and appear in system prompt."""
    dennett.add_concession("The explanatory gap language is genuinely useful as a heuristic.")
    assert len(dennett.concessions) == 1
    prompt = dennett._build_system_prompt()
    assert "explanatory gap" in prompt


def test_agent_reset_clears_turn_history(dennett):
    """reset_session clears turn_history but not concessions."""
    dennett.add_concession("Test point.")
    dennett.reset_session()
    assert dennett.turn_history == []
    assert len(dennett.concessions) == 1  # concessions persist


def test_all_agent_yamls_load(mock_router):
    """All 6 philosopher YAML files load without error."""
    yamls = list(AGENTS_DIR.glob("*.yaml"))
    assert len(yamls) == 6, f"Expected 6 agent YAMLs, found {len(yamls)}"
    for yml in yamls:
        agent = PhilosopherAgent.from_yaml(yml, mock_router)
        assert agent.id
        assert len(agent.fallback_quotes) >= 3
        assert len(agent.axioms) >= 2
