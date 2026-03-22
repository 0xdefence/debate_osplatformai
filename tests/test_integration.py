# tests/test_integration.py
"""
Integration test — full debate lifecycle with mocked LLM.
Verifies: engine → store → output pipeline all work together.
"""

import asyncio
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from engine.agent import ArgumentResponse
from engine.debate import DebateEngine, DebateConfig
from engine.router import ModelRouter
from engine.synthesis import SynthesisResult
from memory.store import DebateStore


MOCK_ARGUMENT = ArgumentResponse(
    target="all",
    argument="Consciousness is nothing over and above functional organisation.",
    type="opening",
    confidence=0.9,
)

MOCK_REBUTTAL = ArgumentResponse(
    target="dennett",
    argument="This misses the hard problem entirely — functional organisation leaves qualia unexplained.",
    type="rebuttal",
    confidence=0.88,
)

MOCK_SYNTHESIS = SynthesisResult(
    verdict="Neither philosopher shifted position.",
    who_moved=[],
    who_held=["dennett", "chalmers"],
    unresolved_crux="Whether functional accounts exhaust phenomenal consciousness.",
    thread_hook="A debate with no resolution is sometimes the most honest outcome.",
)


@pytest.mark.asyncio
async def test_full_debate_pipeline():
    """Complete debate lifecycle: engine → store → output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        store = DebateStore(db_path)

        events = []
        async def capture(event_type, payload):
            events.append(event_type)

        mock_router = MagicMock(spec=ModelRouter)
        mock_router.complete_structured = AsyncMock(side_effect=[
            MOCK_ARGUMENT, MOCK_REBUTTAL,   # opening round (2 agents)
            MOCK_REBUTTAL, MOCK_ARGUMENT,   # rebuttal round
            MOCK_SYNTHESIS,                  # synthesis
        ])

        from engine.synthesis import SynthesisAgent
        from engine.agent import PhilosopherAgent

        mock_synth = MagicMock(spec=SynthesisAgent)
        mock_synth.synthesise = AsyncMock(return_value=MOCK_SYNTHESIS)

        # Build minimal agent mocks
        def _make_agent(agent_id: str, label: str):
            a = MagicMock(spec=PhilosopherAgent)
            a.id = agent_id
            a.label = label
            a.color_hex = "#888"
            a.concessions = []
            a.respond = AsyncMock(side_effect=[MOCK_ARGUMENT, MOCK_REBUTTAL, MOCK_REBUTTAL, MOCK_ARGUMENT])
            a.reset_session = MagicMock()
            return a

        engine = DebateEngine(router=mock_router, store=store, on_event=capture)
        engine._synthesis_agent = mock_synth
        engine._agents = {
            "dennett": _make_agent("dennett", "Dennett"),
            "chalmers": _make_agent("chalmers", "Chalmers"),
        }
        engine._topics = [{"id": "test", "text": "Is consciousness functional?", "splits": ["dennett", "chalmers"]}]
        engine._destabilisers = ["Consider the Chinese Room."]
        engine._loaded = True

        config = DebateConfig(
            topic_id="test",
            participant_ids=["dennett", "chalmers"],
            num_turns=1,
        )

        result = await engine.run(config)

        # Verify result
        assert result.debate_id
        assert len(result.transcript) >= 2
        assert result.synthesis.verdict

        # Verify persistence
        transcript = store.get_transcript(result.debate_id)
        assert len(transcript) >= 2
        assert transcript[0]["agent_id"] in ("dennett", "chalmers")

        # Verify events fired
        from engine.constants import EVT_DEBATE_STARTED, EVT_ARGUMENT, EVT_DEBATE_ENDED
        assert EVT_DEBATE_STARTED in events
        assert EVT_ARGUMENT in events
        assert EVT_DEBATE_ENDED in events

        store.close()


@pytest.mark.asyncio
async def test_router_fallback_chain():
    """If primary model fails, agent uses fallback quotes."""
    from engine.agent import PhilosopherAgent
    from engine.router import RouterError
    from engine.constants import AGENTS_DIR

    mock_router = MagicMock(spec=ModelRouter)
    mock_router.complete_structured = AsyncMock(side_effect=RouterError("API down"))
    mock_router.complete = AsyncMock(side_effect=RouterError("API down"))

    yaml_path = AGENTS_DIR / "dennett.yaml"
    if not yaml_path.exists():
        pytest.skip("Agent YAML not yet created")

    agent = PhilosopherAgent.from_yaml(yaml_path, mock_router)
    response = await agent.respond(
        topic="Is consciousness irreducible?",
        history=[],
    )
    assert response.argument in agent.fallback_quotes
