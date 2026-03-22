# personas/library.py
"""
PersonaLibrary — loads and indexes all persona YAML files.

Provides fast lookup by ID, and semantic search by ideological profile
for use by the PanelSelector.
"""

import logging
import yaml
from dataclasses import dataclass, field
from pathlib import Path

from engine.router import ModelRouter

logger = logging.getLogger(__name__)

PROFILES_DIR = Path(__file__).parent / "profiles"


@dataclass
class PersonaProfile:
    """
    Lightweight persona descriptor — loaded from YAML, used for selection.
    Full AgentV2 is only instantiated for agents actually in the debate.
    """
    id: str
    label: str
    age: int
    nationality: str
    profession: str
    political_economy: str
    epistemology: str
    religion: str
    social_values: str
    geopolitical_lens: str
    epistemic_style: str
    emotional_register: str
    challenge_response: str
    axioms: list[str]
    blind_spots: list[str]
    color_hex: str
    # Full YAML data for agent instantiation
    _raw: dict = field(repr=False)


class PersonaLibrary:
    """
    Indexed library of all available persona profiles.

    Usage:
        library = PersonaLibrary()
        profiles = library.all()
        valentina = library.get("valentina_cruz")
        marxists = library.filter(political_economy="marxist")
    """

    def __init__(self, profiles_dir: Path = PROFILES_DIR):
        self._profiles: dict[str, PersonaProfile] = {}
        self._load_all(profiles_dir)

    def _load_all(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        count = 0
        for yml in sorted(directory.glob("*.yaml")):
            try:
                with open(yml) as f:
                    data = yaml.safe_load(f)
                profile = self._parse(data)
                self._profiles[profile.id] = profile
                count += 1
            except Exception as e:
                logger.error(f"Failed to load persona {yml}: {e}")
        logger.info(f"PersonaLibrary: loaded {count} profiles from {directory}")

    def _parse(self, data: dict) -> PersonaProfile:
        return PersonaProfile(
            id=data["id"],
            label=data["label"],
            age=data.get("age", 40),
            nationality=data.get("nationality", "Unknown"),
            profession=data.get("profession", "Unknown"),
            political_economy=data.get("political_economy", "liberal"),
            epistemology=data.get("epistemology", "pragmatist"),
            religion=data.get("religion", "secular_atheist"),
            social_values=data.get("social_values", "moderate"),
            geopolitical_lens=data.get("geopolitical_lens", "western_liberal"),
            epistemic_style=data.get("epistemic_style", "empirical_polemicist"),
            emotional_register=data.get("emotional_register", "measured"),
            challenge_response=data.get("challenge_response", "concedes_gracefully"),
            axioms=data.get("axioms", []),
            blind_spots=data.get("blind_spots", []),
            color_hex=data.get("color_hex", "#888888"),
            _raw=data,
        )

    def all(self) -> list[PersonaProfile]:
        return list(self._profiles.values())

    def get(self, persona_id: str) -> PersonaProfile | None:
        return self._profiles.get(persona_id)

    def filter(self, **kwargs) -> list[PersonaProfile]:
        """Filter profiles by any attribute value."""
        result = list(self._profiles.values())
        for key, val in kwargs.items():
            result = [p for p in result if getattr(p, key, None) == val]
        return result

    def __len__(self) -> int:
        return len(self._profiles)
