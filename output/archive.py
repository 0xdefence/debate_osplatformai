# output/archive.py
"""
Generates static HTML debate archive pages for GitHub Pages.

Output structure:
  docs/
    index.html            ← debate listing (auto-updated)
    debates/
      {debate_id}.html    ← individual debate page
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from engine.agent import ArgumentResponse
from engine.synthesis import SynthesisResult

logger = logging.getLogger(__name__)

DOCS_DIR = Path(__file__).parent.parent / "docs"
DEBATES_DIR = DOCS_DIR / "debates"


def generate_debate_page(
    debate_id: str,
    topic_text: str,
    participants: list[dict],          # [{"id": ..., "label": ..., "color": ..., "school": ...}]
    transcript: list[ArgumentResponse],
    synthesis: SynthesisResult,
    convergence_score: float,
    destabiliser_fired: bool,
    timestamp: Optional[str] = None,
) -> Path:
    """
    Generate a static HTML page for a single debate.
    Returns the path to the generated file.
    """
    DEBATES_DIR.mkdir(parents=True, exist_ok=True)

    ts = timestamp or datetime.utcnow().isoformat()
    color_map = {p["id"]: p["color"] for p in participants}
    label_map = {p["id"]: p["label"] for p in participants}

    # Build transcript HTML
    turns_html = ""
    for i, arg in enumerate(transcript, 1):
        color = color_map.get(arg.target, "#888")
        label = label_map.get(arg.target, arg.target)
        type_badge = f'<span class="badge badge-{arg.type}">{arg.type}</span>'
        turns_html += f"""
        <div class="turn" style="--agent-color: {color}">
          <div class="turn-head">
            <span class="turn-agent" style="color:{color}">{label}</span>
            {type_badge}
            <span class="turn-num">#{i}</span>
          </div>
          <div class="turn-body">{_escape(arg.argument)}</div>
        </div>"""

    # Build participants HTML
    parts_html = "".join(
        f'<div class="participant" style="border-color:{p["color"]}">'
        f'<span class="p-name" style="color:{p["color"]}">{p["label"]}</span>'
        f'<span class="p-school">{p.get("school", "")}</span></div>'
        for p in participants
    )

    who_moved_text = ", ".join(label_map.get(x, x) for x in synthesis.who_moved) or "None"
    who_held_text = ", ".join(label_map.get(x, x) for x in synthesis.who_held) or "None"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhilosophySwarm — {_escape(topic_text[:60])}</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,400&family=EB+Garamond:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">
<style>
:root {{
  --bg: #0d0906; --border: #2e1f0a; --gold: #c8a040;
  --parchment: #f0e6cc; --muted: #7a5a30;
}}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--parchment); font-family:'EB Garamond',serif; max-width:760px; margin:0 auto; padding:40px 24px 80px; }}
header {{ border-bottom:1px solid var(--border); padding-bottom:24px; margin-bottom:32px; }}
.eyebrow {{ font-size:10px; letter-spacing:3px; text-transform:uppercase; color:var(--muted); margin-bottom:10px; }}
h1 {{ font-family:'Playfair Display',serif; font-size:28px; color:var(--gold); line-height:1.25; margin-bottom:12px; font-style:italic; }}
.meta {{ font-size:12px; color:var(--muted); }}
.participants {{ display:flex; gap:10px; flex-wrap:wrap; margin:20px 0; }}
.participant {{ border:1px solid; border-radius:3px; padding:8px 12px; }}
.p-name {{ font-size:13px; font-weight:600; display:block; }}
.p-school {{ font-size:11px; color:var(--muted); font-style:italic; }}
.synthesis {{ background:#120d08; border:1px solid var(--border); border-left:3px solid var(--gold); padding:18px 20px; margin:24px 0; border-radius:0 4px 4px 0; }}
.synthesis h2 {{ font-family:'Playfair Display',serif; font-size:15px; color:var(--gold); margin-bottom:10px; }}
.synthesis p {{ font-size:14px; color:var(--muted); line-height:1.7; margin-bottom:8px; }}
.synthesis strong {{ color:var(--parchment); }}
.turn {{ border-left:2px solid var(--agent-color,#888); padding:12px 16px; margin-bottom:12px; background:#0f0b06; border-radius:0 4px 4px 0; }}
.turn-head {{ display:flex; align-items:center; gap:10px; margin-bottom:8px; }}
.turn-agent {{ font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px; }}
.turn-num {{ font-size:10px; color:var(--muted); margin-left:auto; }}
.turn-body {{ font-size:15px; line-height:1.7; }}
.badge {{ font-size:9px; padding:2px 7px; border-radius:1px; border:1px solid currentColor; text-transform:uppercase; letter-spacing:0.5px; }}
.badge-opening {{ color:#4a7ab5; }}
.badge-rebuttal {{ color:#c05840; }}
.badge-support {{ color:#78a850; }}
.badge-question {{ color:#c8b840; }}
.transcript-head {{ font-family:'Playfair Display',serif; font-size:18px; color:var(--parchment); margin:28px 0 16px; }}
.back {{ display:inline-block; font-size:12px; color:var(--muted); text-decoration:none; margin-bottom:28px; letter-spacing:0.3px; }}
.back:hover {{ color:var(--gold); }}
.thread-hook {{ font-style:italic; color:var(--gold); font-size:16px; margin-top:20px; border-top:1px solid var(--border); padding-top:16px; }}
</style>
</head>
<body>
<a href="../index.html" class="back">← All debates</a>
<header>
  <div class="eyebrow">PhilosophySwarm · Oxford Common Room · {ts[:10]}</div>
  <h1>{_escape(topic_text)}</h1>
  <div class="meta">Debate ID: {debate_id} · Convergence: {convergence_score:.2f} · {"Destabiliser fired" if destabiliser_fired else "No destabiliser needed"}</div>
</header>

<div class="participants">{parts_html}</div>

<div class="synthesis">
  <h2>Synthesis</h2>
  <p>{_escape(synthesis.verdict)}</p>
  <p><strong>Moved:</strong> {_escape(who_moved_text)}</p>
  <p><strong>Held firm:</strong> {_escape(who_held_text)}</p>
  <p><strong>Unresolved crux:</strong> {_escape(synthesis.unresolved_crux)}</p>
  <div class="thread-hook">"{_escape(synthesis.thread_hook)}"</div>
</div>

<div class="transcript-head">Full Transcript</div>
{turns_html}
</body>
</html>"""

    out_path = DEBATES_DIR / f"{debate_id}.html"
    out_path.write_text(html, encoding="utf-8")
    logger.info(f"Archive page written: {out_path}")

    _update_index(debate_id, topic_text, participants, synthesis, ts, convergence_score)
    return out_path


def _update_index(
    debate_id: str,
    topic_text: str,
    participants: list[dict],
    synthesis: SynthesisResult,
    timestamp: str,
    convergence_score: float,
) -> None:
    """Update or create docs/index.html with the new debate entry."""
    index_path = DOCS_DIR / "index.html"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing entries from a JSON sidecar file
    sidecar = DOCS_DIR / "debates.json"
    entries: list[dict] = []
    if sidecar.exists():
        entries = json.loads(sidecar.read_text())

    entries.insert(0, {
        "id": debate_id,
        "topic": topic_text[:100],
        "participants": [p["label"] for p in participants],
        "verdict": synthesis.verdict[:150],
        "controversy": 1.0 - convergence_score,
        "timestamp": timestamp[:10],
    })
    sidecar.write_text(json.dumps(entries, indent=2))

    # Regenerate index HTML
    rows_html = ""
    for e in entries[:50]:  # cap at 50
        controversy_pct = int(e["controversy"] * 100)
        rows_html += f"""
    <a href="debates/{e['id']}.html" class="entry">
      <div class="entry-meta">{e['timestamp']} · {', '.join(e['participants'][:2])}</div>
      <div class="entry-topic">{_escape(e['topic'])}</div>
      <div class="entry-verdict">{_escape(e['verdict'])}</div>
      <div class="entry-bar"><div class="entry-fill" style="width:{controversy_pct}%"></div></div>
    </a>"""

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PhilosophySwarm — Debate Archive</title>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=EB+Garamond:ital,wght@0,400;1,400&display=swap" rel="stylesheet">
<style>
:root {{ --bg:#0d0906; --border:#2e1f0a; --gold:#c8a040; --parchment:#f0e6cc; --muted:#7a5a30; }}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--parchment); font-family:'EB Garamond',serif; max-width:720px; margin:0 auto; padding:40px 24px 80px; }}
h1 {{ font-family:'Playfair Display',serif; font-size:40px; font-weight:900; color:var(--gold); margin-bottom:6px; }}
.sub {{ font-size:14px; color:var(--muted); font-style:italic; margin-bottom:36px; }}
.entry {{ display:block; text-decoration:none; color:inherit; border:1px solid var(--border); padding:16px 18px; margin-bottom:10px; border-radius:3px; transition:border-color .15s; background:#0f0b06; }}
.entry:hover {{ border-color:#5a3a14; }}
.entry-meta {{ font-size:10px; text-transform:uppercase; letter-spacing:1px; color:var(--muted); margin-bottom:6px; }}
.entry-topic {{ font-size:16px; color:var(--parchment); font-style:italic; margin-bottom:6px; line-height:1.4; }}
.entry-verdict {{ font-size:13px; color:var(--muted); margin-bottom:10px; line-height:1.5; }}
.entry-bar {{ height:2px; background:#1a1206; border-radius:1px; }}
.entry-fill {{ height:100%; background:var(--gold); border-radius:1px; opacity:0.6; }}
.bar-label {{ font-size:9px; color:var(--muted); text-align:right; margin-top:3px; letter-spacing:.5px; }}
</style>
</head>
<body>
<h1>PhilosophySwarm</h1>
<div class="sub">Autonomous philosophical debates — sorted by controversy</div>
{rows_html}
</body>
</html>"""

    index_path.write_text(index_html, encoding="utf-8")
    logger.info(f"Index updated: {index_path}")


def _escape(text: str) -> str:
    return (text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;"))
