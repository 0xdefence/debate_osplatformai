# moderation/moderator.py
"""
ModeratorAgent — facilitates, referees, and synthesises debates.

Has elevated capabilities that regular agents do not:
- Can mute, warn, and redirect agents
- Can inject destabilising prompts
- Can call a formal vote
- Can summarise any thread on demand
- Can invite new agents with specified profiles
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Callable, Awaitable, Optional

from engine.agent import ArgumentResponse
from engine.router import ModelRouter
from engine.synthesis import SynthesisAgent, SynthesisResult
from moderation.fallacies import FallacyDetector, FallacyResult
from moderation.harm import HarmFilter, HarmResult

logger = logging.getLogger(__name__)

# Type for agent status
AgentStatus = dict  # {"id": str, "muted_turns": int, "warnings": int}

_MODERATOR_SYSTEM = """You are the Moderator for a high-stakes philosophical debate.
Your role:
- Facilitate productive discourse, not suppress it
- Intervene only when necessary (logical fallacy uncorrected, personal abuse, harmful content)
- Inject questions that deepen the debate when it stagnates
- Ensure underrepresented perspectives get space
- Call votes at natural conclusion points

You have no ideological position. You care about process, not outcome.
Your interventions are brief, authoritative, and fair."""


@dataclass
class ModerationDecision:
    """Result of moderating a single message."""
    approved: bool          # can this message be posted?
    original_text: str
    modified_text: str | None   # if the agent was asked to rephrase, this is their revised version
    fallacy_result: FallacyResult | None
    harm_result: HarmResult | None
    warning_issued: bool
    agent_muted: bool
    injected_prompt: str | None   # if the moderator is injecting something after this message


@dataclass
class VoteResult:
    """Result of a formal vote called by the Moderator."""
    motion: str
    votes_for: list[str]     # agent IDs
    votes_against: list[str]
    abstentions: list[str]
    rationales: dict[str, str]   # {agent_id: brief rationale}


class ModeratorAgent:
    """
    The debate moderator — runs asynchronously alongside the debate engine.

    Usage:
        moderator = ModeratorAgent(router)
        decision = await moderator.moderate_message(
            argument=response,
            agent_id="valentina_cruz",
            debate_context=transcript,
        )
        if decision.approved:
            # post the message
        if decision.injected_prompt:
            # inject the prompt into the next turn
    """

    def __init__(
        self,
        router: ModelRouter,
        threshold: str = "standard",   # harm filter threshold
        fallacy_sensitivity: float = 0.7,
        on_event: Optional[Callable[[str, dict], Awaitable[None]]] = None,
    ):
        self.router = router
        self.fallacy_detector = FallacyDetector(router, fallacy_sensitivity)
        self.harm_filter = HarmFilter(router, threshold)
        self.synthesis_agent = SynthesisAgent(router)
        self.on_event = on_event
        self._agent_status: dict[str, AgentStatus] = {}
        self._turn_count = 0
        self._last_intervention_turn = 0

    # ── Core moderation ───────────────────────────────────────────────────────

    async def moderate_message(
        self,
        argument: ArgumentResponse,
        agent_id: str,
        debate_context: list[ArgumentResponse],
    ) -> ModerationDecision:
        """
        Moderate a single message before it's posted to the debate.
        Returns a ModerationDecision indicating whether to approve, modify, or block.
        """
        self._turn_count += 1
        status = self._agent_status.setdefault(agent_id, {"muted_turns": 0, "warnings": 0})

        # Check if agent is currently muted
        if status["muted_turns"] > 0:
            status["muted_turns"] -= 1
            await self._emit("moderator.muted_turn_skipped", {
                "agent_id": agent_id,
                "remaining_mute": status["muted_turns"],
            })
            return ModerationDecision(
                approved=False, original_text=argument.argument, modified_text=None,
                fallacy_result=None, harm_result=None,
                warning_issued=False, agent_muted=True, injected_prompt=None,
            )

        # Check harm
        harm = await self.harm_filter.check(argument.argument)
        if harm.should_block:
            if harm.action == "mute":
                status["muted_turns"] = 3
                await self._emit("moderator.agent_muted", {
                    "agent_id": agent_id, "reason": harm.reason, "turns": 3,
                })
                return ModerationDecision(
                    approved=False, original_text=argument.argument, modified_text=None,
                    fallacy_result=None, harm_result=harm,
                    warning_issued=True, agent_muted=True, injected_prompt=None,
                )
            else:
                # Request rephrase
                revised = await self._request_rephrase(agent_id, argument.argument, harm.reason or "harm concern")
                if revised:
                    argument = ArgumentResponse(
                        target=argument.target, argument=revised,
                        type=argument.type, confidence=argument.confidence,
                    )
                else:
                    status["warnings"] += 1
                    return ModerationDecision(
                        approved=False, original_text=argument.argument, modified_text=None,
                        fallacy_result=None, harm_result=harm,
                        warning_issued=True, agent_muted=False, injected_prompt=None,
                    )

        # Check fallacies
        fallacy = await self.fallacy_detector.check(argument.argument)
        if fallacy.detected:
            status["warnings"] += 1
            revised = await self._request_rephrase(agent_id, argument.argument, fallacy.correction_prompt)
            if revised:
                argument = ArgumentResponse(
                    target=argument.target, argument=f"[revised] {revised}",
                    type=argument.type, confidence=argument.confidence,
                )
                await self._emit("moderator.fallacy_corrected", {
                    "agent_id": agent_id, "fallacy": fallacy.fallacy,
                })
            else:
                # Post with flag
                flagged_text = f"[⚠ {fallacy.fallacy}] {argument.argument}"
                argument = ArgumentResponse(
                    target=argument.target, argument=flagged_text,
                    type=argument.type, confidence=argument.confidence,
                )
                await self._emit("moderator.fallacy_flagged", {
                    "agent_id": agent_id, "fallacy": fallacy.fallacy,
                })

        # Periodic facilitation check
        injected = await self._consider_facilitation(debate_context)

        return ModerationDecision(
            approved=True,
            original_text=argument.argument,
            modified_text=argument.argument,
            fallacy_result=fallacy,
            harm_result=harm,
            warning_issued=harm.tier != "none" or fallacy.detected,
            agent_muted=False,
            injected_prompt=injected,
        )

    async def _request_rephrase(self, agent_id: str, original: str, reason: str) -> str | None:
        """Ask an agent to rephrase. Returns the rephrased text or None if it fails."""
        try:
            response = await self.router.complete(
                messages=[{
                    "role": "user",
                    "content": (
                        f"Your argument was flagged by the Moderator: {reason}\n\n"
                        f"Original: {original}\n\n"
                        f"Please rephrase your argument to make the same point without this issue. "
                        f"Be concise — 1–2 sentences."
                    ),
                }],
                max_tokens=150,
                temperature=0.7,
            )
            return response
        except Exception:
            return None

    # ── Facilitation ──────────────────────────────────────────────────────────

    async def _consider_facilitation(self, context: list[ArgumentResponse]) -> str | None:
        """
        Decide whether to inject a facilitation prompt.
        Returns a prompt string or None.
        Fires at most every 6 turns.
        """
        if self._turn_count - self._last_intervention_turn < 6:
            return None
        if len(context) < 4:
            return None

        # Check if any agent hasn't spoken in a long time
        recent_speakers = {a.target for a in context[-6:]}
        all_known = {a.target for a in context}
        silent = all_known - recent_speakers
        if silent:
            agent = next(iter(silent))
            self._last_intervention_turn = self._turn_count
            return f"{agent}: You have been quiet — what is your position on what has been said?"

        return None

    async def call_vote(
        self,
        motion: str,
        agents: list,   # list of PhilosopherAgent or AgentV2
    ) -> VoteResult:
        """
        Conduct a formal vote among all participants.
        Each agent receives the motion and produces a for/against/abstain vote + rationale.
        """
        votes_for, votes_against, abstentions, rationales = [], [], [], {}

        vote_tasks = [self._get_vote(agent, motion) for agent in agents]
        results = await asyncio.gather(*vote_tasks, return_exceptions=True)

        for agent, result in zip(agents, results):
            if isinstance(result, Exception):
                abstentions.append(agent.id)
                rationales[agent.id] = "Unable to vote."
            else:
                vote, rationale = result
                rationales[agent.id] = rationale
                if vote == "for": votes_for.append(agent.id)
                elif vote == "against": votes_against.append(agent.id)
                else: abstentions.append(agent.id)

        await self._emit("moderator.vote_complete", {
            "motion": motion,
            "for": votes_for, "against": votes_against, "abstentions": abstentions,
        })

        return VoteResult(motion, votes_for, votes_against, abstentions, rationales)

    async def _get_vote(self, agent, motion: str) -> tuple[str, str]:
        """Get a single agent's vote."""
        response = await agent.router.complete(
            messages=[{
                "role": "user",
                "content": (
                    f"The Moderator has called a formal vote on: {motion}\n\n"
                    f"Vote for, against, or abstain. Provide a single sentence rationale.\n"
                    f"Format: VOTE: [for/against/abstain] | RATIONALE: [one sentence]"
                ),
            }],
            system=agent._build_system_prompt(),
            max_tokens=60,
        )
        vote_text = response.lower()
        if "vote:" in vote_text:
            vote_section = vote_text.split("vote:")[1][:15]
            if "for" in vote_section:
                vote = "for"
            elif "against" in vote_section:
                vote = "against"
            else:
                vote = "abstain"
        else:
            vote = "abstain"
        rationale = response.split("RATIONALE:", 1)[-1].strip() if "RATIONALE:" in response else response[:100]
        return vote, rationale

    async def generate_synthesis(
        self,
        topic: str,
        transcript: list[ArgumentResponse],
        participant_labels: dict[str, str],
    ) -> SynthesisResult:
        """Generate a post-debate synthesis brief."""
        return await self.synthesis_agent.synthesise(topic, transcript, participant_labels)

    async def _emit(self, event_type: str, payload: dict) -> None:
        if self.on_event:
            try:
                await self.on_event(event_type, payload)
            except Exception as e:
                logger.error(f"Moderator event callback error: {e}")
