# personas/generator.py
"""
ProceduralPersonaGenerator — generates new agent personas on-demand.

Generated personas are unique combinations of demographic + ideological traits
drawn from realistic distributions. They are given names and brief backstories
via LLM, then stored in the library for reuse.
"""

import logging
import random
import yaml
from dataclasses import dataclass
from pathlib import Path

from engine.router import ModelRouter

logger = logging.getLogger(__name__)

# Trait pools — draw from these to generate diverse personas
NATIONALITIES = [
    "Brazilian", "Nigerian", "Indian", "German", "Japanese", "Mexican", "Iranian",
    "South African", "Australian", "Pakistani", "Indonesian", "French", "Russian",
    "Egyptian", "Kenyan", "Colombian", "Thai", "Polish", "Argentinian", "Canadian",
]

PROFESSIONS = [
    "economist", "soldier", "doctor", "teacher", "lawyer", "journalist", "engineer",
    "farmer", "artist", "philosopher", "politician", "aid worker", "entrepreneur",
    "union organiser", "scientist", "priest", "nurse", "software developer",
    "factory worker", "investment banker", "filmmaker", "architect", "diplomat",
]

POLITICAL_ECONOMY = ["marxist", "social_democrat", "liberal", "libertarian", "conservative", "authoritarian"]
EPISTEMOLOGY = ["strict_empiricist", "pragmatist", "rationalist", "intuitionist", "post_structuralist"]
RELIGION = ["secular_atheist", "secular_cultural", "secular_catholic", "moderate_theist", "devout_theist", "spiritual_nonreligious"]
SOCIAL_VALUES = ["progressive", "liberal", "moderate", "conservative", "traditionalist"]
GEOPOLITICAL_LENS = ["western_liberal", "post_colonial", "confucian", "islamic", "african_communal", "nationalist", "cosmopolitan"]
EPISTEMIC_STYLE = ["socratic", "empirical_polemicist", "anecdotal", "theoretical", "rhetorical", "deconstructive"]
EMOTIONAL_REGISTER = ["cold", "measured", "passionate", "sardonic", "anxious", "righteous", "playful"]
CHALLENGE_RESPONSE = ["doubles_down", "concedes_gracefully", "deflects", "gets_angry", "gets_more_precise"]


@dataclass
class GeneratedPersona:
    id: str
    yaml_data: dict


class ProceduralPersonaGenerator:
    """
    Generates new personas for debates where the library doesn't provide
    sufficient coverage.

    Usage:
        generator = ProceduralPersonaGenerator(router, output_dir)
        persona = await generator.generate(geopolitical_lens="african_communal")
    """

    def __init__(self, router: ModelRouter, output_dir: Path):
        self.router = router
        self.output_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        self._counter = 0

    async def generate(self, **forced_traits) -> GeneratedPersona:
        """
        Generate a new persona. forced_traits pin specific attributes.
        """
        traits = {
            "political_economy": random.choice(POLITICAL_ECONOMY),
            "epistemology": random.choice(EPISTEMOLOGY),
            "religion": random.choice(RELIGION),
            "social_values": random.choice(SOCIAL_VALUES),
            "geopolitical_lens": random.choice(GEOPOLITICAL_LENS),
            "epistemic_style": random.choice(EPISTEMIC_STYLE),
            "emotional_register": random.choice(EMOTIONAL_REGISTER),
            "challenge_response": random.choice(CHALLENGE_RESPONSE),
            "nationality": random.choice(NATIONALITIES),
            "profession": random.choice(PROFESSIONS),
            "age": random.randint(24, 72),
        }
        traits.update(forced_traits)

        # Generate name, backstory, and axioms via LLM
        profile_text = await self.router.complete(
            messages=[{
                "role": "user",
                "content": self._build_generation_prompt(traits),
            }],
            max_tokens=300,
        )

        # Parse the generated profile
        yaml_data = self._parse_generated_profile(profile_text, traits)
        persona_id = yaml_data["id"]

        # Save to disk for reuse
        out_path = self.output_dir / f"{persona_id}.yaml"
        with open(out_path, "w") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True)

        logger.info(f"Generated persona: {persona_id} ({traits['nationality']} {traits['profession']})")
        return GeneratedPersona(id=persona_id, yaml_data=yaml_data)

    def _build_generation_prompt(self, traits: dict) -> str:
        return f"""
Create a debate persona with these characteristics:
- Age: {traits['age']}
- Nationality: {traits['nationality']}
- Profession: {traits['profession']}
- Political economy: {traits['political_economy']}
- Geopolitical lens: {traits['geopolitical_lens']}
- Religion: {traits['religion']}
- Epistemic style: {traits['epistemic_style']}
- Emotional register: {traits['emotional_register']}

Respond in this exact format:
NAME: [realistic first and last name for this nationality]
ID: [snake_case version of name]
BACKSTORY: [2 sentences of biographical context — specific, not generic]
AXIOM_1: [core belief this person would never abandon]
AXIOM_2: [second core belief]
AXIOM_3: [third core belief]
FALLBACK_1: [a quote this person might say in a debate]
FALLBACK_2: [another quote]
RHETORICAL_STYLE: [one sentence describing how they argue]
"""

    def _parse_generated_profile(self, text: str, traits: dict) -> dict:
        """Parse the LLM-generated profile text into a YAML-ready dict."""
        lines = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
                 for line in text.strip().splitlines() if ":" in line}

        self._counter += 1
        persona_id = lines.get("ID", f"generated_{self._counter:04d}")

        return {
            "id": persona_id,
            "label": lines.get("NAME", f"Agent {self._counter}"),
            "age": traits["age"],
            "nationality": traits["nationality"],
            "profession": traits["profession"],
            "political_economy": traits["political_economy"],
            "epistemology": traits["epistemology"],
            "religion": traits["religion"],
            "social_values": traits["social_values"],
            "geopolitical_lens": traits["geopolitical_lens"],
            "epistemic_style": traits["epistemic_style"],
            "emotional_register": traits["emotional_register"],
            "challenge_response": traits["challenge_response"],
            "color_hex": f"#{random.randint(0x404040, 0xC0C0C0):06x}",
            "axioms": [
                lines.get("AXIOM_1", "Evidence should guide belief."),
                lines.get("AXIOM_2", "Context matters for all claims."),
                lines.get("AXIOM_3", "Power relations shape discourse."),
            ],
            "blind_spots": [],
            "fallback_quotes": [
                lines.get("FALLBACK_1", "I disagree with the premise of this question."),
                lines.get("FALLBACK_2", "The evidence does not support that conclusion."),
            ],
            "concession_threshold": 0.70,
            "rhetorical_style": lines.get("RHETORICAL_STYLE", "Direct and evidence-based."),
            "system_prompt": self._default_system_prompt(),
        }

    def _default_system_prompt(self) -> str:
        return """You are {label} — {age}-year-old {profession} from {nationality}.

Your unshakeable commitments:
{axioms}

{concessions}

Rhetorical style: {rhetorical_style}

Rules:
- Respond in 2–4 sentences, max {max_tokens} tokens
- Stay in character — your background shapes how you see everything
- Engage specifically with what was just said
- Your blind spots affect you even if you don't know it"""
