#!/usr/bin/env python3
# main.py
"""
PhilosophySwarm CLI

Usage:
  python main.py                              # random topic, random pair
  python main.py --topic "free_will"          # specific topic ID
  python main.py --agents dennett chalmers    # specific agents
  python main.py --turns 6                    # more rebuttal turns
  python main.py --model gpt-4o              # override model
  python main.py --no-archive                # skip HTML generation
  python main.py --list-topics               # show available topic IDs
  python main.py --list-agents               # show available agent IDs
"""

import argparse
import asyncio
import logging
import os
import sys
import yaml
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from engine.constants import TOPICS_FILE, AGENTS_DIR, EVT_ARGUMENT, EVT_SYNTHESIS, EVT_DEBATE_STARTED
from engine.debate import DebateEngine, DebateConfig
from engine.router import ModelRouter
from memory.store import DebateStore
from output import OutputPipeline


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        level=level,
        datefmt="%H:%M:%S",
    )
    # Quieten noisy libraries unless verbose
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.ERROR)
        logging.getLogger("anthropic").setLevel(logging.ERROR)
        logging.getLogger("openai").setLevel(logging.ERROR)
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


def _print_bold(text: str) -> None:
    print(f"\033[1m{text}\033[0m")


def _print_color(text: str, color_code: int) -> None:
    print(f"\033[{color_code}m{text}\033[0m")


async def _live_event_handler(event_type: str, payload: dict) -> None:
    """Pretty-print debate events to the terminal as they happen."""
    if event_type == EVT_DEBATE_STARTED:
        print()
        _print_bold(f"╔══ DEBATE {payload['debate_id']} ══╗")
        _print_bold(f"Motion: {payload['topic']}")
        participants = " vs ".join(p["label"] for p in payload["participants"])
        print(f"Participants: {participants}")
        print("─" * 60)

    elif event_type == EVT_ARGUMENT:
        label = payload.get("agent_label", payload["agent_id"])
        arg_type = payload["type"].upper()
        target = payload["target"]
        argument = payload["argument"]
        target_str = f" → {target}" if target != "all" else ""
        print(f"\n[Turn {payload['turn']}] {label} [{arg_type}{target_str}]")
        print(f"  {argument}")

    elif event_type == EVT_SYNTHESIS:
        print("\n" + "─" * 60)
        _print_bold("SYNTHESIS")
        print(f"  {payload['verdict']}")
        if payload.get("unresolved_crux"):
            print(f"\n  Unresolved: {payload['unresolved_crux']}")
        if payload.get("thread_hook"):
            print(f"\n  \"{payload['thread_hook']}\"")


async def run_debate(args: argparse.Namespace) -> None:
    if args.model:
        os.environ["DEFAULT_MODEL"] = args.model

    router = ModelRouter()
    store = DebateStore()

    engine = DebateEngine(
        router=router,
        store=store,
        on_event=_live_event_handler,
    )

    config = DebateConfig(
        topic_id=args.topic if args.topic else None,
        participant_ids=args.agents if args.agents else None,
        num_turns=args.turns,
        enable_convergence=not args.no_convergence,
    )

    result = await engine.run(config)

    if not args.no_archive or not args.no_thread:
        pipeline = OutputPipeline(
            enable_archive=not args.no_archive,
            enable_thread=not args.no_thread,
            enable_kindling=not args.no_kindling,
        )
        await pipeline.run(result)

    print(f"\n✓ Debate {result.debate_id} complete. {len(result.transcript)} turns.")
    if not args.no_archive:
        print(f"  Archive: docs/debates/{result.debate_id}.html")


def list_topics() -> None:
    with open(TOPICS_FILE) as f:
        data = yaml.safe_load(f)
    print("\nAvailable topics:")
    for t in data["motions"]:
        print(f"  {t['id']:<20} {t['text'][:70]}...")


def list_agents() -> None:
    print("\nAvailable agents:")
    for yml in sorted(AGENTS_DIR.glob("*.yaml")):
        with open(yml) as f:
            data = yaml.safe_load(f)
        print(f"  {data['id']:<12} {data['label']} ({data['school']})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PhilosophySwarm — autonomous philosophical debate system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--topic", type=str, help="Topic ID from motions.yaml (default: random)")
    parser.add_argument("--agents", nargs="+", help="Agent IDs to include (default: random pair)")
    parser.add_argument("--turns", type=int, default=4, help="Number of rebuttal rounds (default: 4)")
    parser.add_argument("--model", type=str, help="Override DEFAULT_MODEL (e.g. gpt-4o, ollama/llama3:8b)")
    parser.add_argument("--no-archive", action="store_true", help="Skip HTML archive generation")
    parser.add_argument("--no-thread", action="store_true", help="Skip X thread formatting")
    parser.add_argument("--no-kindling", action="store_true", help="Skip Kindling webhook")
    parser.add_argument("--no-convergence", action="store_true", help="Disable convergence detection")
    parser.add_argument("--list-topics", action="store_true", help="List available topic IDs and exit")
    parser.add_argument("--list-agents", action="store_true", help="List available agent IDs and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logging")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.list_topics:
        list_topics()
        sys.exit(0)

    if args.list_agents:
        list_agents()
        sys.exit(0)

    asyncio.run(run_debate(args))


if __name__ == "__main__":
    main()
