# tests/test_personas.py
import pytest
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import yaml

from personas.library import PersonaLibrary
from personas.selector import PanelSelector
from engine.router import ModelRouter


@pytest.fixture
def library(tmp_path):
    """Library with minimal test personas."""
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    # Create two opposing personas
    for persona_data, filename in [
        ({
            "id": "marxist_test", "label": "Marx Test", "age": 40,
            "nationality": "German", "profession": "philosopher",
            "political_economy": "marxist", "epistemology": "empiricist",
            "religion": "secular_atheist", "social_values": "progressive",
            "geopolitical_lens": "post_colonial", "epistemic_style": "theoretical",
            "emotional_register": "passionate", "challenge_response": "doubles_down",
            "axioms": ["Capital exploits labour."],
            "blind_spots": [], "fallback_quotes": ["Test quote."],
            "color_hex": "#ff0000", "concession_threshold": 0.7,
            "rhetorical_style": "aggressive",
            "system_prompt": "You are {label}. {axioms} {concessions}"
        }, "marxist_test.yaml"),
        ({
            "id": "libertarian_test", "label": "Lib Test", "age": 35,
            "nationality": "American", "profession": "economist",
            "political_economy": "libertarian", "epistemology": "rationalist",
            "religion": "secular_atheist", "social_values": "liberal",
            "geopolitical_lens": "western_liberal", "epistemic_style": "empirical_polemicist",
            "emotional_register": "cold", "challenge_response": "gets_more_precise",
            "axioms": ["Markets allocate resources efficiently."],
            "blind_spots": [], "fallback_quotes": ["Freedom is paramount."],
            "color_hex": "#0000ff", "concession_threshold": 0.8,
            "rhetorical_style": "precise",
            "system_prompt": "You are {label}. {axioms} {concessions}"
        }, "libertarian_test.yaml"),
    ]:
        (profiles_dir / filename).write_text(yaml.dump(persona_data))
    return PersonaLibrary(profiles_dir)


def test_library_loads_profiles(library):
    assert len(library) == 2


def test_library_get_by_id(library):
    p = library.get("marxist_test")
    assert p is not None
    assert p.label == "Marx Test"


def test_library_filter(library):
    marxists = library.filter(political_economy="marxist")
    assert len(marxists) == 1
    assert marxists[0].id == "marxist_test"


@pytest.mark.asyncio
async def test_panel_selector_finds_opposition(library):
    selector = PanelSelector(library)
    spec = await selector.select(
        motion="Should capital be collectively owned?",
        panel_size=2,
        router=None,   # use heuristic fault lines
    )
    ids = [p.id for p in spec.profiles]
    assert "marxist_test" in ids
    assert "libertarian_test" in ids


@pytest.mark.asyncio
async def test_panel_selector_respects_fixed_ids(library):
    selector = PanelSelector(library)
    spec = await selector.select(
        motion="Test motion",
        panel_size=2,
        fixed_ids=["marxist_test"],
    )
    ids = [p.id for p in spec.profiles]
    assert "marxist_test" in ids
