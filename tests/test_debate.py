# tests/test_debate.py
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

from engine.agent import ArgumentResponse
from engine.debate import DebateEngine, DebateConfig
from engine.router import ModelRouter
from engine.synthesis import SynthesisResult


@pytest.fixture
def mock_router():
    router = MagicMock(spec=ModelRouter)
    router.complete_structured = AsyncMock(return_value=ArgumentResponse(
        target="all",
        argument="Consciousness requires no special explanation beyond functional accounts.",
        type="opening",
        confidence=0.9,
    ))
    router.complete = AsyncMock(return_value="Test argument text.")
    return router


@pytest.fixture
def mock_synthesis():
    return SynthesisResult(
        verdict="The debate was inconclusive.",
        who_moved=[],
        who_held=["dennett", "chalmers"],
        unresolved_crux="The nature of qualia.",
        thread_hook="Two philosophers entered. Neither left convinced.",
    )


@pytest.mark.asyncio
async def test_debate_runs_and_returns_result(mock_router, mock_synthesis):
    """A complete debate run returns a DebateResult with transcript."""
    from engine.synthesis import SynthesisAgent
    from memory.store import DebateStore

    mock_store = MagicMock(spec=DebateStore)
    mock_store.get_concessions.return_value = []
    mock_store.get_transcript.return_value = []

    mock_synth = MagicMock(spec=SynthesisAgent)
    mock_synth.synthesise = AsyncMock(return_value=mock_synthesis)

    engine = DebateEngine(router=mock_router, store=mock_store)
    engine._synthesis_agent = mock_synth

    # Patch _ensure_loaded to avoid file I/O in unit test
    from engine.agent import PhilosopherAgent
    mock_agent_a = MagicMock(spec=PhilosopherAgent)
    mock_agent_a.id = "dennett"
    mock_agent_a.label = "Daniel Dennett"
    mock_agent_a.color_hex = "#4a7ab5"
    mock_agent_a.concessions = []
    mock_agent_a.respond = AsyncMock(return_value=ArgumentResponse(
        target="all", argument="Test.", type="opening", confidence=0.9
    ))
    mock_agent_a.reset_session = MagicMock()

    mock_agent_b = MagicMock(spec=PhilosopherAgent)
    mock_agent_b.id = "chalmers"
    mock_agent_b.label = "David Chalmers"
    mock_agent_b.color_hex = "#78a850"
    mock_agent_b.concessions = []
    mock_agent_b.respond = AsyncMock(return_value=ArgumentResponse(
        target="dennett", argument="Rebuttal.", type="rebuttal", confidence=0.8
    ))
    mock_agent_b.reset_session = MagicMock()

    engine._agents = {"dennett": mock_agent_a, "chalmers": mock_agent_b}
    engine._topics = [{"id": "test", "text": "Is consciousness irreducible?", "splits": ["dennett", "chalmers"]}]
    engine._destabilisers = ["Consider the Chinese Room."]
    engine._loaded = True

    config = DebateConfig(
        topic_id="test",
        participant_ids=["dennett", "chalmers"],
        num_turns=1,
    )
    result = await engine.run(config)

    assert result.debate_id
    assert len(result.transcript) > 0
    assert result.synthesis.verdict


@pytest.mark.asyncio
async def test_events_emitted_during_debate(mock_router, mock_synthesis):
    """Events are emitted for each stage of the debate."""
    events = []

    async def capture(event_type, payload):
        events.append(event_type)

    from engine.synthesis import SynthesisAgent
    from memory.store import DebateStore
    from engine.agent import PhilosopherAgent

    mock_store = MagicMock(spec=DebateStore)
    mock_store.get_concessions.return_value = []

    engine = DebateEngine(router=mock_router, store=mock_store, on_event=capture)

    mock_agent = MagicMock(spec=PhilosopherAgent)
    mock_agent.id = "dennett"
    mock_agent.label = "Dennett"
    mock_agent.color_hex = "#fff"
    mock_agent.concessions = []
    mock_agent.respond = AsyncMock(return_value=ArgumentResponse(
        target="all", argument="Test.", type="opening", confidence=0.9
    ))
    mock_agent.reset_session = MagicMock()

    mock_agent_b = MagicMock(spec=PhilosopherAgent)
    mock_agent_b.id = "chalmers"
    mock_agent_b.label = "Chalmers"
    mock_agent_b.color_hex = "#fff"
    mock_agent_b.concessions = []
    mock_agent_b.respond = AsyncMock(return_value=ArgumentResponse(
        target="dennett", argument="Rebuttal.", type="rebuttal", confidence=0.8
    ))
    mock_agent_b.reset_session = MagicMock()

    mock_synth = MagicMock(spec=SynthesisAgent)
    mock_synth.synthesise = AsyncMock(return_value=mock_synthesis)
    engine._synthesis_agent = mock_synth
    engine._agents = {"dennett": mock_agent, "chalmers": mock_agent_b}
    engine._topics = [{"id": "t", "text": "Test?", "splits": ["dennett", "chalmers"]}]
    engine._destabilisers = []
    engine._loaded = True

    await engine.run(DebateConfig(participant_ids=["dennett", "chalmers"], num_turns=1))

    from engine.constants import EVT_DEBATE_STARTED, EVT_DEBATE_ENDED, EVT_SYNTHESIS
    assert EVT_DEBATE_STARTED in events
    assert EVT_SYNTHESIS in events
    assert EVT_DEBATE_ENDED in events
