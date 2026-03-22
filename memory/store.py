# memory/store.py
"""SQLite persistence for debate transcripts and agent belief state."""

import json
import sqlite3
import logging
from datetime import datetime, UTC
from pathlib import Path

from engine.constants import DB_PATH_DEFAULT

logger = logging.getLogger(__name__)


class DebateStore:
    """Thread-safe SQLite store for debate history and belief state."""

    def __init__(self, db_path: Path = DB_PATH_DEFAULT):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS debates (
                id          TEXT PRIMARY KEY,
                topic_id    TEXT NOT NULL,
                topic_text  TEXT NOT NULL,
                participants TEXT NOT NULL,    -- JSON array of agent IDs
                started_at  TEXT NOT NULL,
                ended_at    TEXT,
                synthesis   TEXT,
                convergence_score REAL
            );

            CREATE TABLE IF NOT EXISTS arguments (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                debate_id   TEXT NOT NULL REFERENCES debates(id),
                turn        INTEGER NOT NULL,
                agent_id    TEXT NOT NULL,
                target      TEXT NOT NULL,
                argument    TEXT NOT NULL,
                type        TEXT NOT NULL,
                confidence  REAL,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS concessions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id    TEXT NOT NULL,
                debate_id   TEXT NOT NULL,
                point       TEXT NOT NULL,
                created_at  TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_args_debate ON arguments(debate_id);
            CREATE INDEX IF NOT EXISTS idx_conc_agent  ON concessions(agent_id);
        """)
        self._conn.commit()

    # ── Debate lifecycle ──────────────────────────────────────────────────────

    def start_debate(self, debate_id: str, topic_id: str, topic_text: str, participant_ids: list[str]) -> None:
        self._conn.execute(
            "INSERT INTO debates (id, topic_id, topic_text, participants, started_at) VALUES (?,?,?,?,?)",
            (debate_id, topic_id, topic_text, json.dumps(participant_ids), _now())
        )
        self._conn.commit()

    def end_debate(self, debate_id: str, synthesis: str, convergence_score: float) -> None:
        self._conn.execute(
            "UPDATE debates SET ended_at=?, synthesis=?, convergence_score=? WHERE id=?",
            (_now(), synthesis, convergence_score, debate_id)
        )
        self._conn.commit()

    # ── Arguments ─────────────────────────────────────────────────────────────

    def save_argument(self, debate_id: str, turn: int, agent_id: str, argument) -> None:
        """Save an ArgumentResponse to the store."""
        self._conn.execute(
            "INSERT INTO arguments (debate_id, turn, agent_id, target, argument, type, confidence, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (debate_id, turn, agent_id, argument.target, argument.argument, argument.type, argument.confidence, _now())
        )
        self._conn.commit()

    def get_transcript(self, debate_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM arguments WHERE debate_id=? ORDER BY turn", (debate_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Concessions ───────────────────────────────────────────────────────────

    def save_concession(self, agent_id: str, debate_id: str, point: str) -> None:
        self._conn.execute(
            "INSERT INTO concessions (agent_id, debate_id, point, created_at) VALUES (?,?,?,?)",
            (agent_id, debate_id, point, _now())
        )
        self._conn.commit()

    def get_concessions(self, agent_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT point FROM concessions WHERE agent_id=? ORDER BY created_at", (agent_id,)
        ).fetchall()
        return [r["point"] for r in rows]

    def close(self) -> None:
        self._conn.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()
