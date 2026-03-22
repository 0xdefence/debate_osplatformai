# output/__init__.py
"""Output pipeline — called by DebateEngine after each debate."""

import logging
from typing import Optional

from engine.debate import DebateResult
from engine.agent import ArgumentResponse
from output.archive import generate_debate_page
from output.thread import format_thread, print_thread
from output.kindling import KindlingPayload, emit_kindling_webhook

logger = logging.getLogger(__name__)


class OutputPipeline:
    """Runs all configured output adapters after a debate completes."""

    def __init__(
        self,
        enable_archive: bool = True,
        enable_thread: bool = True,
        enable_kindling: bool = True,
        archive_base_url: str = "https://yourusername.github.io/philosophyswarm/debates",
        participant_registry: Optional[dict] = None,  # {id: {label, school, color}}
    ):
        self.enable_archive = enable_archive
        self.enable_thread = enable_thread
        self.enable_kindling = enable_kindling
        self.archive_base_url = archive_base_url
        self.participant_registry = participant_registry or {}

    async def run(self, result: DebateResult) -> None:
        """Run all output adapters for a completed debate."""
        participants = [
            {
                "id": pid,
                "label": self.participant_registry.get(pid, {}).get("label", pid),
                "school": self.participant_registry.get(pid, {}).get("school", ""),
                "color": self.participant_registry.get(pid, {}).get("color", "#888"),
            }
            for pid in result.participants
        ]
        label_map = {p["id"]: p["label"] for p in participants}
        archive_url = None

        if self.enable_archive:
            try:
                path = generate_debate_page(
                    debate_id=result.debate_id,
                    topic_text=result.topic_text,
                    participants=participants,
                    transcript=result.transcript,
                    synthesis=result.synthesis,
                    convergence_score=result.convergence_score,
                    destabiliser_fired=result.destabiliser_fired,
                )
                archive_url = f"{self.archive_base_url}/{result.debate_id}.html"
                logger.info(f"Archive: {path}")
            except Exception as e:
                logger.error(f"Archive generation failed: {e}")

        if self.enable_thread:
            try:
                thread = format_thread(
                    debate_id=result.debate_id,
                    topic_text=result.topic_text,
                    transcript=result.transcript,
                    synthesis=result.synthesis,
                    label_map=label_map,
                    archive_base_url=self.archive_base_url,
                )
                print_thread(thread)
            except Exception as e:
                logger.error(f"Thread formatting failed: {e}")

        if self.enable_kindling:
            try:
                payload = KindlingPayload(
                    event="debate.completed",
                    debate_id=result.debate_id,
                    topic=result.topic_text,
                    participants=participants,
                    transcript=[
                        {"agent_id": a.target, "argument": a.argument, "type": a.type, "target": a.target}
                        for a in result.transcript
                    ],
                    synthesis={
                        "verdict": result.synthesis.verdict,
                        "who_moved": result.synthesis.who_moved,
                        "who_held": result.synthesis.who_held,
                        "unresolved_crux": result.synthesis.unresolved_crux,
                        "thread_hook": result.synthesis.thread_hook,
                    },
                    archive_url=archive_url,
                )
                await emit_kindling_webhook(payload)
            except Exception as e:
                logger.error(f"Kindling webhook failed: {e}")
