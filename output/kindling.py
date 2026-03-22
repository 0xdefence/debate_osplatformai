# output/kindling.py
"""
Kindling integration — emits a webhook event after each debate.

Kindling is the narrative generation pipeline in OpenClaw.
It treats debate transcripts as raw story material with characters,
a conflict arc, and a resolution. This module fires the webhook.

Set KINDLING_WEBHOOK_URL in .env to enable. Silently skips if not set.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class KindlingPayload:
    event: str                    # "debate.completed"
    debate_id: str
    topic: str
    participants: list[dict]      # [{id, label, school}]
    transcript: list[dict]        # [{agent_id, argument, type, target}]
    synthesis: dict               # {verdict, who_moved, who_held, unresolved_crux, thread_hook}
    archive_url: Optional[str]


async def emit_kindling_webhook(payload: KindlingPayload) -> bool:
    """
    POST the debate payload to the Kindling webhook URL.

    Returns True on success, False if disabled or on error.
    """
    url = os.getenv("KINDLING_WEBHOOK_URL", "")
    if not url:
        logger.debug("KINDLING_WEBHOOK_URL not set — skipping webhook")
        return False

    try:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                json=asdict(payload),
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status == 200:
                    logger.info(f"Kindling webhook sent for debate {payload.debate_id}")
                    return True
                else:
                    logger.warning(f"Kindling webhook returned {resp.status}")
                    return False
    except ImportError:
        logger.warning("aiohttp not installed — cannot send Kindling webhook. pip install aiohttp")
        return False
    except Exception as e:
        logger.error(f"Kindling webhook failed: {e}")
        return False
