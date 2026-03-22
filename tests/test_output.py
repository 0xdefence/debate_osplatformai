# tests/test_output.py
import pytest
from pathlib import Path
from engine.agent import ArgumentResponse
from engine.synthesis import SynthesisResult
from output.thread import format_thread, Thread
from output.archive import generate_debate_page, _escape


SAMPLE_TRANSCRIPT = [
    ArgumentResponse(target="all", argument="The hard problem is a grammatical illusion.", type="opening", confidence=0.95),
    ArgumentResponse(target="dennett", argument="It is most certainly not — qualia are irreducible.", type="rebuttal", confidence=0.9),
    ArgumentResponse(target="chalmers", argument="You are just restating the confusion.", type="rebuttal", confidence=0.85),
    ArgumentResponse(target="dennett", argument="And you are explaining it away rather than explaining it.", type="rebuttal", confidence=0.88),
]

SAMPLE_SYNTHESIS = SynthesisResult(
    verdict="Neither philosopher moved.",
    who_moved=[],
    who_held=["dennett", "chalmers"],
    unresolved_crux="Whether phenomenal concepts pick out something beyond functional facts.",
    thread_hook="Two philosophers. Four turns. Zero consensus.",
)

PARTICIPANTS = [
    {"id": "dennett", "label": "Daniel Dennett", "color": "#4a7ab5", "school": "Eliminative Materialism"},
    {"id": "chalmers", "label": "David Chalmers", "color": "#78a850", "school": "Property Dualism"},
]


def test_thread_produces_five_tweets():
    thread = format_thread(
        debate_id="test-001",
        topic_text="Is consciousness irreducible?",
        transcript=SAMPLE_TRANSCRIPT,
        synthesis=SAMPLE_SYNTHESIS,
        label_map={"dennett": "Dennett", "chalmers": "Chalmers"},
    )
    assert len(thread.tweets) == 5
    assert all(len(t) <= 280 for t in thread.tweets)


def test_thread_hook_in_first_tweet():
    thread = format_thread(
        debate_id="test-002",
        topic_text="Motion.",
        transcript=SAMPLE_TRANSCRIPT,
        synthesis=SAMPLE_SYNTHESIS,
        label_map={},
    )
    assert SAMPLE_SYNTHESIS.thread_hook in thread.tweets[0]


def test_archive_generates_file(tmp_path, monkeypatch):
    """Archive page generates valid HTML file."""
    import output.archive as archive_mod
    monkeypatch.setattr(archive_mod, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(archive_mod, "DEBATES_DIR", tmp_path / "debates")

    path = generate_debate_page(
        debate_id="abc123",
        topic_text="Test motion.",
        participants=PARTICIPANTS,
        transcript=SAMPLE_TRANSCRIPT,
        synthesis=SAMPLE_SYNTHESIS,
        convergence_score=0.45,
        destabiliser_fired=False,
    )
    assert path.exists()
    content = path.read_text()
    assert "Test motion" in content
    assert "Dennett" in content
    assert "gramm" in content   # from the argument text


def test_escape_handles_special_chars():
    assert _escape("<script>") == "&lt;script&gt;"
    assert _escape("A & B") == "A &amp; B"
