# api/main.py
"""
PhilosophySwarm FastAPI server.

Endpoints:
  POST /debates/start          ← start a debate, returns debate_id
  GET  /debates/{id}           ← get debate status + transcript
  GET  /debates                ← list recent debates
  POST /debates/{id}/inject    ← inject a new topic mid-session
  WS   /debates/{id}/live      ← real-time event stream
  GET  /agents                 ← list available agents
  GET  /topics                 ← list available topics
  GET  /health                 ← healthcheck

Run: uvicorn api.main:app --reload --port 8000
"""

import asyncio
import json
import logging
import os
import yaml
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from engine.constants import AGENTS_DIR, TOPICS_FILE
from engine.debate import DebateEngine, DebateConfig
from engine.router import ModelRouter
from memory.store import DebateStore
from output import OutputPipeline

logger = logging.getLogger(__name__)
app = FastAPI(title="PhilosophySwarm API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared state (single-process; use Redis for multi-instance)
_router = ModelRouter()
_store = DebateStore()
_debate_events: dict[str, list[dict]] = {}     # debate_id → [events]
_active_debates: set[str] = set()
_ws_clients: dict[str, list[WebSocket]] = {}   # debate_id → [ws]


# ── Models ────────────────────────────────────────────────────────────────────

class StartDebateRequest(BaseModel):
    topic_id: Optional[str] = None
    agent_ids: Optional[list[str]] = None
    num_turns: int = 4
    model: Optional[str] = None


class InjectTopicRequest(BaseModel):
    topic_text: str


# ── Event helpers ─────────────────────────────────────────────────────────────

async def _broadcast(debate_id: str, event_type: str, payload: dict) -> None:
    """Store event and broadcast to connected WebSocket clients."""
    event = {"type": event_type, **payload}
    _debate_events.setdefault(debate_id, []).append(event)

    dead = []
    for ws in _ws_clients.get(debate_id, []):
        try:
            await ws.send_text(json.dumps(event))
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in _ws_clients.get(debate_id, []):
            _ws_clients.get(debate_id, []).remove(ws)


async def _run_debate_bg(debate_id_holder: list, config: DebateConfig, model_override: Optional[str]) -> None:
    """Run debate in background, collecting events."""
    if model_override:
        os.environ["DEFAULT_MODEL"] = model_override

    router = ModelRouter()

    async def on_event(event_type: str, payload: dict) -> None:
        did = debate_id_holder[0] if debate_id_holder else "unknown"
        await _broadcast(did, event_type, payload)

    engine = DebateEngine(router=router, store=_store, on_event=on_event)
    result = await engine.run(config)
    debate_id_holder[0] = result.debate_id
    _active_debates.discard(result.debate_id)

    pipeline = OutputPipeline()
    await pipeline.run(result)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "active_debates": len(_active_debates)}


@app.get("/agents")
async def list_agents():
    agents = []
    for yml in sorted(AGENTS_DIR.glob("*.yaml")):
        with open(yml) as f:
            d = yaml.safe_load(f)
        agents.append({
            "id": d["id"],
            "label": d["label"],
            "school": d["school"],
            "color": d.get("color_hex", "#888"),
        })
    return {"agents": agents}


@app.get("/topics")
async def list_topics():
    with open(TOPICS_FILE) as f:
        data = yaml.safe_load(f)
    return {"topics": data["motions"]}


@app.post("/debates/start")
async def start_debate(req: StartDebateRequest, background_tasks: BackgroundTasks):
    import uuid
    debate_id = str(uuid.uuid4())[:8]
    _active_debates.add(debate_id)
    _debate_events[debate_id] = []

    config = DebateConfig(
        topic_id=req.topic_id,
        participant_ids=req.agent_ids,
        num_turns=req.num_turns,
    )

    # Run in background so the response returns immediately
    holder = [debate_id]
    background_tasks.add_task(_run_debate_bg, holder, config, req.model)

    return {"debate_id": debate_id, "status": "started"}


@app.get("/debates/{debate_id}")
async def get_debate(debate_id: str):
    transcript = _store.get_transcript(debate_id)
    events = _debate_events.get(debate_id, [])
    active = debate_id in _active_debates
    return {
        "debate_id": debate_id,
        "active": active,
        "event_count": len(events),
        "transcript": transcript,
    }


@app.get("/debates")
async def list_debates(limit: int = 20):
    rows = _store._conn.execute(
        "SELECT id, topic_text, participants, started_at, synthesis FROM debates ORDER BY started_at DESC LIMIT ?",
        (limit,)
    ).fetchall()
    return {"debates": [dict(r) for r in rows]}


@app.websocket("/debates/{debate_id}/live")
async def debate_ws(websocket: WebSocket, debate_id: str):
    await websocket.accept()
    _ws_clients.setdefault(debate_id, []).append(websocket)

    # Replay past events so late-joining clients catch up
    for event in _debate_events.get(debate_id, []):
        await websocket.send_text(json.dumps(event))

    try:
        while True:
            # Keep alive — client sends ping, we send pong
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        if websocket in _ws_clients.get(debate_id, []):
            _ws_clients.get(debate_id, []).remove(websocket)
