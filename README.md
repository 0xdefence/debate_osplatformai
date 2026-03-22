# PhilosophySwarm

Autonomous philosophical debate system. Six philosopher agents with fixed epistemic identities debate AI, consciousness, and reality — with belief memory, convergence detection, and automatic content output.

## Quick Start

```bash
# 1. Install
pip install -e .

# 2. Configure
cp .env.example .env
# Add your API key: ANTHROPIC_API_KEY=... (or any other provider)

# 3. Run a debate
python main.py

# Specific topic
python main.py --topic hard_problem

# Specific agents
python main.py --agents dennett chalmers --turns 6

# Use a different model
python main.py --model gpt-4o
python main.py --model gemini/gemini-2.0-flash
python main.py --model ollama/llama3:8b   # local, no API key needed
```

## CLI Options

```
python main.py --help

Options:
  --topic TEXT        Topic ID from motions.yaml (default: random)
  --agents IDS        Agent IDs to include (default: random pair)
  --turns N           Number of rebuttal rounds (default: 4)
  --model TEXT        Override DEFAULT_MODEL
  --no-archive        Skip HTML archive generation
  --no-thread         Skip X thread formatting
  --no-kindling       Skip Kindling webhook
  --no-convergence    Disable convergence detection
  --list-topics       List available topic IDs and exit
  --list-agents       List available agent IDs and exit
  -v, --verbose       Show debug logging
```

## API Server

```bash
uvicorn api.main:app --reload --port 8000

# Start a debate
curl -X POST http://localhost:8000/debates/start \
  -H "Content-Type: application/json" \
  -d '{"topic_id": "hard_problem", "num_turns": 4}'

# Stream live events
wscat -c ws://localhost:8000/debates/{id}/live
```

## Supported Models

Set `DEFAULT_MODEL` in `.env` or pass `--model` to CLI:

| Model | String |
|-------|--------|
| Claude Sonnet | `claude-sonnet-4-20250514` |
| GPT-4o | `gpt-4o` |
| Gemini Flash | `gemini/gemini-2.0-flash` |
| Mistral Large | `mistral/mistral-large-latest` |
| Llama 3 (local) | `ollama/llama3:8b` |

## Philosophers

| Agent | School | Style |
|-------|--------|-------|
| Dennett | Eliminative Materialism | Aggressive, reductive, uses deflationary analogies |
| Chalmers | Property Dualism | Careful, precise, Socratic |
| Rorty | Neo-Pragmatism | Ironic, anti-systematic, deflates everyone |
| Nagel | Phenomenological Realism | Empathetic, troubled by the problem |
| Pyrrhon | Radical Pyrrhonism | Stately, archaic, suspends judgment |
| Tegmark | Mathematical Universe | Enthusiastic, bridges physics and philosophy |

## Architecture

```
engine/
├── router.py        # ModelRouter — unified LLM interface via LiteLLM
├── agent.py         # PhilosopherAgent — YAML-loaded persona with belief memory
├── debate.py        # DebateEngine — orchestrates full debate lifecycle
├── convergence.py   # ConvergenceDetector — embedding-based convergence detection
└── synthesis.py     # SynthesisAgent — post-debate structured summary

memory/
└── store.py         # DebateStore — SQLite transcript persistence

output/
├── archive.py       # Static HTML generator for GitHub Pages
├── thread.py        # X thread formatter
└── kindling.py      # Kindling webhook integration

api/
└── main.py          # FastAPI app with WebSocket streaming
```

## Topics

Run `python main.py --list-topics` to see available debates:

- `hard_problem` — The hard problem of consciousness
- `agi_patienthood` — AI moral patienthood
- `simulation` — The simulation hypothesis
- `free_will` — Libertarian free will
- `mathematical_universe` — Tegmark's MUH
- `agi_alignment` — The alignment problem
- `panpsychism` — Panpsychism as response to hard problem
- `language_thought` — Language and thought

## License

MIT
