# engine/constants.py
"""Project-wide constants. No magic strings elsewhere."""

from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
AGENTS_DIR = ROOT_DIR / "agents"
TOPICS_FILE = ROOT_DIR / "topics" / "motions.yaml"
PROVIDERS_FILE = ROOT_DIR / "providers.yaml"
DB_PATH_DEFAULT = ROOT_DIR / "data" / "debates.db"

# Debate mechanics
MIN_TURNS = 4
MAX_TURNS = 8
CONVERGENCE_THRESH = 0.78     # cosine sim above this → inject destabiliser
REPULSION_THRESH = 0.45       # below this → agents are too far apart, no action needed
MAX_TOKENS_DEFAULT = 200
FALLBACK_MAX_TOKENS = 160

# Argument types
ARG_OPENING = "opening"
ARG_REBUTTAL = "rebuttal"
ARG_SUPPORT = "support"
ARG_QUESTION = "question"

# Event types (for WebSocket / logging)
EVT_DEBATE_STARTED = "debate.started"
EVT_ARGUMENT = "debate.argument"
EVT_CONVERGENCE = "debate.convergence_warning"
EVT_DESTABILISED = "debate.destabilised"
EVT_SYNTHESIS = "debate.synthesis"
EVT_DEBATE_ENDED = "debate.ended"
