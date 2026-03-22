# engine/debate.py
"""
DebateEngine — orchestrates a complete philosophical debate.

Flow:
  1. Select participants (2–4 agents)
  2. Inject topic
  3. Opening round (each agent states position)
  4. Rebuttal rounds (directed arguments, N turns)
  5. Convergence check after each round → inject destabiliser if needed
  6. Synthesis
  7. Persist to store
  8. Emit events throughout
"""

import asyncio
import logging
import random
import uuid
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Awaitable, Optional

from engine.agent import PhilosopherAgent, ArgumentResponse
from engine.constants import (
    AGENTS_DIR, TOPICS_FILE, MIN_TURNS, MAX_TURNS,
    ARG_OPENING, ARG_REBUTTAL,
    EVT_DEBATE_STARTED, EVT_ARGUMENT, EVT_CONVERGENCE,
    EVT_DESTABILISED, EVT_SYNTHESIS, EVT_DEBATE_ENDED,
)
from engine.convergence import ConvergenceDetector
from engine.router import ModelRouter
from engine.synthesis import SynthesisAgent, SynthesisResult
from memory.store import DebateStore

logger = logging.getLogger(__name__)

# Event callback type: receives (event_type, payload_dict)
EventCallback = Callable[[str, dict], Awaitable[None]]


@dataclass
class DebateConfig:
    topic_id: Optional[str] = None        # None = random
    participant_ids: Optional[list[str]] = None  # None = random pair
    num_turns: int = 4                    # rebuttal turns after opening
    enable_convergence: bool = True
    auto_select_participants: bool = True


@dataclass
class DebateResult:
    debate_id: str
    topic_text: str
    participants: list[str]
    transcript: list[ArgumentResponse]
    synthesis: SynthesisResult
    convergence_score: float
    destabiliser_fired: bool


class DebateEngine:
    """
    Orchestrates a single philosophical debate.

    Usage:
        router = ModelRouter()
        engine = DebateEngine(router)
        result = await engine.run(config=DebateConfig())
    """

    def __init__(
        self,
        router: ModelRouter,
        store: Optional[DebateStore] = None,
        on_event: Optional[EventCallback] = None,
    ):
        self.router = router
        self.store = store or DebateStore()
        self.on_event = on_event
        self._synthesis_agent = SynthesisAgent(router)
        self._agents: dict[str, PhilosopherAgent] = {}
        self._topics: list[dict] = []
        self._destabilisers: list[str] = []
        self._loaded = False

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        # Load agents
        for yaml_path in sorted(AGENTS_DIR.glob("*.yaml")):
            agent = PhilosopherAgent.from_yaml(yaml_path, self.router)
            # Restore long-term concessions from store
            concessions = self.store.get_concessions(agent.id)
            agent.concessions = concessions
            self._agents[agent.id] = agent
            logger.debug(f"Loaded agent: {agent.id} ({len(concessions)} prior concessions)")

        # Load topics
        with open(TOPICS_FILE) as f:
            data = yaml.safe_load(f)
        self._topics = data["motions"]
        self._destabilisers = data.get("destabilisers", [])
        self._loaded = True
        logger.info(f"DebateEngine loaded: {len(self._agents)} agents, {len(self._topics)} topics")

    # ── Main entry point ──────────────────────────────────────────────────────

    async def run(self, config: DebateConfig = None) -> DebateResult:
        """Run a complete debate and return the result."""
        if config is None:
            config = DebateConfig()

        self._ensure_loaded()

        debate_id = str(uuid.uuid4())[:8]
        topic = self._select_topic(config)
        participants = self._select_participants(config, topic)

        logger.info(f"[{debate_id}] Starting debate: {topic['id']}")
        logger.info(f"[{debate_id}] Participants: {[p.id for p in participants]}")

        self.store.start_debate(
            debate_id,
            topic["id"],
            topic["text"],
            [p.id for p in participants],
        )

        await self._emit(EVT_DEBATE_STARTED, {
            "debate_id": debate_id,
            "topic": topic["text"],
            "participants": [{"id": p.id, "label": p.label, "color": p.color_hex} for p in participants],
        })

        transcript: list[ArgumentResponse] = []
        convergence_score = 0.0
        destabiliser_fired = False
        detector = ConvergenceDetector() if config.enable_convergence else None
        turn = 0

        # ── Opening round ─────────────────────────────────────────────────────
        logger.info(f"[{debate_id}] Opening round")
        for agent in participants:
            response = await agent.respond(topic["text"], transcript, target="all", turn_type=ARG_OPENING)
            transcript.append(response)
            self.store.save_argument(debate_id, turn, agent.id, response)
            turn += 1
            await self._emit(EVT_ARGUMENT, {
                "debate_id": debate_id,
                "turn": turn,
                "agent_id": agent.id,
                "agent_label": agent.label,
                "argument": response.argument,
                "type": response.type,
                "target": response.target,
            })
            # Small delay to avoid rate limits
            await asyncio.sleep(0.5)

        # ── Rebuttal rounds ───────────────────────────────────────────────────
        for round_num in range(config.num_turns):
            logger.info(f"[{debate_id}] Rebuttal round {round_num + 1}/{config.num_turns}")

            # Rotate through participants, each targeting someone who just spoke
            for i, agent in enumerate(participants):
                target_agent = participants[(i + 1) % len(participants)]

                # Convergence check before each argument
                if detector and len(transcript) >= 4:
                    destabiliser = detector.check(transcript)
                    convergence_score = detector.last_score
                    if destabiliser:
                        destabiliser_fired = True
                        await self._emit(EVT_CONVERGENCE, {
                            "debate_id": debate_id,
                            "score": convergence_score,
                            "destabiliser": destabiliser,
                        })
                        logger.info(f"[{debate_id}] Destabiliser: {destabiliser[:60]}...")

                        # Inject destabiliser into the next agent's prompt
                        response = await agent.respond(
                            topic["text"] + f"\n\nConsider this: {destabiliser}",
                            transcript,
                            target=target_agent.id,
                            turn_type=ARG_REBUTTAL,
                        )
                        await self._emit(EVT_DESTABILISED, {
                            "debate_id": debate_id,
                            "agent_id": agent.id,
                        })
                    else:
                        response = await agent.respond(
                            topic["text"], transcript,
                            target=target_agent.id,
                            turn_type=ARG_REBUTTAL,
                        )
                else:
                    response = await agent.respond(
                        topic["text"], transcript,
                        target=target_agent.id,
                        turn_type=ARG_REBUTTAL,
                    )

                transcript.append(response)
                self.store.save_argument(debate_id, turn, agent.id, response)
                turn += 1

                await self._emit(EVT_ARGUMENT, {
                    "debate_id": debate_id,
                    "turn": turn,
                    "agent_id": agent.id,
                    "agent_label": agent.label,
                    "argument": response.argument,
                    "type": response.type,
                    "target": response.target,
                })

                await asyncio.sleep(0.5)

        # ── Synthesis ─────────────────────────────────────────────────────────
        logger.info(f"[{debate_id}] Running synthesis")
        participant_labels = {p.id: p.label for p in participants}
        synthesis = await self._synthesis_agent.synthesise(topic["text"], transcript, participant_labels)

        self.store.end_debate(debate_id, synthesis.verdict, convergence_score)

        await self._emit(EVT_SYNTHESIS, {
            "debate_id": debate_id,
            "verdict": synthesis.verdict,
            "who_moved": synthesis.who_moved,
            "who_held": synthesis.who_held,
            "unresolved_crux": synthesis.unresolved_crux,
            "thread_hook": synthesis.thread_hook,
        })

        await self._emit(EVT_DEBATE_ENDED, {"debate_id": debate_id})

        return DebateResult(
            debate_id=debate_id,
            topic_text=topic["text"],
            participants=[p.id for p in participants],
            transcript=transcript,
            synthesis=synthesis,
            convergence_score=convergence_score,
            destabiliser_fired=destabiliser_fired,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _select_topic(self, config: DebateConfig) -> dict:
        if config.topic_id:
            matches = [t for t in self._topics if t["id"] == config.topic_id]
            if matches:
                return matches[0]
            logger.warning(f"Topic '{config.topic_id}' not found — selecting randomly")
        return random.choice(self._topics)

    def _select_participants(self, config: DebateConfig, topic: dict) -> list[PhilosopherAgent]:
        if config.participant_ids:
            agents = [self._agents[pid] for pid in config.participant_ids if pid in self._agents]
            if len(agents) >= 2:
                # Reset session state
                for agent in agents:
                    agent.reset_session()
                return agents
        # Prefer agents listed in the topic's 'splits' field
        preferred = topic.get("splits", [])
        available = [self._agents[pid] for pid in preferred if pid in self._agents]
        if len(available) >= 2:
            selected = random.sample(available, min(2, len(available)))
        else:
            selected = random.sample(list(self._agents.values()), 2)
        # Reset session state
        for agent in selected:
            agent.reset_session()
        return selected

    async def _emit(self, event_type: str, payload: dict) -> None:
        if self.on_event:
            try:
                await self.on_event(event_type, payload)
            except Exception as e:
                logger.error(f"Event callback failed ({event_type}): {e}")
