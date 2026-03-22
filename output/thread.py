# output/thread.py
"""
X (Twitter) thread formatter for PhilosophySwarm debates.

Produces a list of tweet strings ready for posting via X API v2.
Does NOT post — posting is handled separately (AUTO_POST_X env flag).
"""

import logging
import os
from dataclasses import dataclass

from engine.agent import ArgumentResponse
from engine.synthesis import SynthesisResult

logger = logging.getLogger(__name__)

TWEET_MAX = 270   # leave room for URLs/indices


@dataclass
class Thread:
    tweets: list[str]
    debate_id: str
    archive_url: str


def format_thread(
    debate_id: str,
    topic_text: str,
    transcript: list[ArgumentResponse],
    synthesis: SynthesisResult,
    label_map: dict[str, str],           # {agent_id: display_label}
    archive_base_url: str = "https://0xdefence.github.io/philosophyswarm/debates",
) -> Thread:
    """
    Format a debate as an X thread.

    Structure:
      Tweet 0: Hook + motion
      Tweet 1: Best clash (most direct rebuttal)
      Tweet 2: Counter-rebuttal
      Tweet 3: Synthesis verdict
      Tweet 4: Unresolved crux + archive link
    """
    archive_url = f"{archive_base_url}/{debate_id}.html"
    tweets = []

    # Tweet 0: Hook
    hook = synthesis.thread_hook
    tweets.append(_truncate(
        f"PhilosophySwarm:\n\n\"{hook}\"\n\nMotion: {topic_text}",
        add_suffix=f"\n\n1/5"
    ))

    # Tweet 1–2: Two best exchanges from transcript
    rebuttals = [a for a in transcript if a.type == "rebuttal"]
    if len(rebuttals) >= 2:
        r1 = rebuttals[0]
        label1 = label_map.get(r1.target, r1.target)
        tweets.append(_truncate(
            f"{label1.upper()}:\n\n\"{r1.argument}\"",
            add_suffix="\n\n2/5"
        ))
        r2 = rebuttals[1]
        label2 = label_map.get(r2.target, r2.target)
        tweets.append(_truncate(
            f"{label2.upper()} fires back:\n\n\"{r2.argument}\"",
            add_suffix="\n\n3/5"
        ))
    else:
        # Fall back to any arguments
        for arg in transcript[1:3]:
            label = label_map.get(arg.target, arg.target)
            tweets.append(_truncate(
                f"{label.upper()}:\n\n\"{arg.argument}\"",
                add_suffix=f"\n\n{len(tweets)+1}/5"
            ))

    # Tweet 3: Verdict
    tweets.append(_truncate(
        f"Synthesis:\n\n{synthesis.verdict}",
        add_suffix="\n\n4/5"
    ))

    # Tweet 4: Crux + link
    tweets.append(_truncate(
        f"Unresolved:\n\n{synthesis.unresolved_crux}\n\nFull transcript:",
        add_suffix=f"\n{archive_url}\n\n5/5"
    ))

    logger.info(f"Thread formatted: {len(tweets)} tweets for debate {debate_id}")
    return Thread(tweets=tweets, debate_id=debate_id, archive_url=archive_url)


def _truncate(text: str, add_suffix: str = "") -> str:
    """Truncate text to fit within TWEET_MAX including suffix."""
    max_body = TWEET_MAX - len(add_suffix)
    if len(text) > max_body:
        text = text[:max_body - 3] + "..."
    return text + add_suffix


def print_thread(thread: Thread) -> None:
    """Pretty-print a thread to stdout."""
    print(f"\n{'─' * 60}")
    print(f"X Thread — debate {thread.debate_id}")
    print(f"{'─' * 60}")
    for i, tweet in enumerate(thread.tweets, 1):
        print(f"\n[Tweet {i}]\n{tweet}")
    print(f"\n{'─' * 60}\n")
