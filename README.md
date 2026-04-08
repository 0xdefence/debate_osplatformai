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

Routing is configured per alias in [providers.yaml](providers.yaml). Set `DEFAULT_MODEL`
in `.env` or pass `--model` on the CLI to either an alias name or a fully-qualified
`provider:model` string.

| Alias | Provider | Model | API key env |
|-------|----------|-------|-------------|
| `smart` (default) | anthropic | claude-sonnet-4-20250514 | `ANTHROPIC_API_KEY` |
| `synthesis` | anthropic | claude-sonnet-4-20250514 | `ANTHROPIC_API_KEY` |
| `fast` | google | gemini-2.0-flash | `GEMINI_API_KEY` |
| `gpt4o` | openai | gpt-4o | `OPENAI_API_KEY` |
| `groq-llama` | openai_compatible | llama-3.3-70b-versatile | `GROQ_API_KEY` |
| `deepseek` | openai_compatible | deepseek-chat | `DEEPSEEK_API_KEY` |
| `mistral-large` | openai_compatible | mistral-large-latest | `MISTRAL_API_KEY` |
| `local` | openai_compatible | llama3:8b (Ollama) | — |

Supported providers: `anthropic`, `openai`, `google`, `openai_compatible`. The
last one accepts any OpenAI-API-compatible endpoint (Groq, DeepSeek, Together,
OpenRouter, Fireworks, Mistral, Ollama, LM Studio, vLLM, …) — add a new alias
in `providers.yaml` with `base_url` + `api_key_env`. The router is in-house;
**no `litellm` dependency**.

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
├── router.py        # ModelRouter — in-house multi-provider LLM dispatcher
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
