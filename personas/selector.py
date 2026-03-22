# personas/selector.py
"""
PanelSelector — chooses agents whose profiles maximise productive disagreement
on the fault lines activated by a given motion.

Strategy:
1. Parse the motion into fault lines (political, epistemic, cultural, etc.)
2. For each fault line, score each persona for how strongly they sit on each side
3. Select a panel that maximises coverage and opposition across all fault lines
4. Ensure demographic diversity as a secondary constraint
"""

import logging
import random
from dataclasses import dataclass

from personas.library import PersonaLibrary, PersonaProfile
from engine.router import ModelRouter

logger = logging.getLogger(__name__)

# Fault line definitions — which persona axes matter for each domain
FAULT_LINE_AXES = {
    "ownership": ["political_economy", "geopolitical_lens"],
    "technology": ["epistemology", "epistemic_style"],
    "religion": ["religion", "social_values"],
    "nationalism": ["geopolitical_lens", "political_economy"],
    "ethics": ["epistemology", "social_values"],
    "inequality": ["political_economy", "geopolitical_lens"],
    "science": ["epistemology", "religion"],
    "AI_governance": ["political_economy", "geopolitical_lens", "epistemology"],
}

# Political economy opposition pairs
OPPOSITION_MAP = {
    "political_economy": {
        "marxist": ["libertarian", "conservative"],
        "social_democrat": ["libertarian", "conservative"],
        "liberal": ["marxist", "authoritarian"],
        "libertarian": ["marxist", "social_democrat", "authoritarian"],
        "conservative": ["marxist", "progressive"],
        "authoritarian": ["libertarian", "liberal"],
    },
    "geopolitical_lens": {
        "post_colonial": ["western_liberal", "nationalist"],
        "western_liberal": ["post_colonial", "confucian", "islamic"],
        "confucian": ["western_liberal", "post_colonial"],
        "islamic": ["western_liberal", "secular_atheist"],
        "african_communal": ["libertarian", "western_liberal"],
        "nationalist": ["cosmopolitan", "post_colonial"],
        "cosmopolitan": ["nationalist"],
    },
    "religion": {
        "devout_theist": ["secular_atheist"],
        "moderate_theist": ["strict_empiricist"],
        "secular_atheist": ["devout_theist", "spiritual_nonreligious"],
    },
}


@dataclass
class PanelSpec:
    """Describes why a panel was selected."""
    profiles: list[PersonaProfile]
    fault_lines_covered: list[str]
    opposition_pairs: list[tuple[str, str]]   # (persona_id, persona_id) pairs expected to clash


class PanelSelector:
    """
    Selects a debate panel for a given motion.

    Usage:
        selector = PanelSelector(library)
        spec = await selector.select(
            motion="AGI should be common property...",
            panel_size=8,
            router=router,
        )
    """

    def __init__(self, library: PersonaLibrary):
        self.library = library

    async def select(
        self,
        motion: str,
        panel_size: int = 6,
        router: ModelRouter | None = None,
        fixed_ids: list[str] | None = None,
    ) -> PanelSpec:
        """
        Select a panel for the given motion.

        Args:
            motion: the debate motion text
            panel_size: target number of agents
            router: if provided, use LLM to identify fault lines
            fixed_ids: persona IDs that must be included
        """
        fault_lines = await self._identify_fault_lines(motion, router)
        logger.info(f"PanelSelector: fault lines identified: {fault_lines}")

        profiles = self.library.all()
        fixed = [self.library.get(pid) for pid in (fixed_ids or []) if self.library.get(pid)]
        remaining_slots = panel_size - len(fixed)

        selected = list(fixed)
        opposition_pairs = []

        for fault_line in fault_lines:
            if len(selected) >= panel_size:
                break
            axes = FAULT_LINE_AXES.get(fault_line, ["political_economy"])
            pair = self._find_opposition_pair(profiles, axes, already_selected=selected)
            if pair:
                for p in pair:
                    if p not in selected and len(selected) < panel_size:
                        selected.append(p)
                opposition_pairs.append((pair[0].id, pair[1].id))

        # Fill remaining slots with diverse profiles
        if len(selected) < panel_size:
            remaining = [p for p in profiles if p not in selected]
            # Prioritise underrepresented geopolitical lenses
            represented_lenses = {p.geopolitical_lens for p in selected}
            diverse = [p for p in remaining if p.geopolitical_lens not in represented_lenses]
            random.shuffle(diverse)
            for p in diverse:
                if len(selected) >= panel_size:
                    break
                selected.append(p)
            # Top up with random if still short
            remainder = [p for p in remaining if p not in selected]
            random.shuffle(remainder)
            selected.extend(remainder[:max(0, panel_size - len(selected))])

        logger.info(f"PanelSelector: selected {len(selected)} agents: {[p.id for p in selected]}")

        return PanelSpec(
            profiles=selected[:panel_size],
            fault_lines_covered=fault_lines,
            opposition_pairs=opposition_pairs,
        )

    def _find_opposition_pair(
        self,
        profiles: list[PersonaProfile],
        axes: list[str],
        already_selected: list[PersonaProfile],
    ) -> list[PersonaProfile] | None:
        """Find two profiles that are opposed on the given axes."""
        for axis in axes:
            opp_map = OPPOSITION_MAP.get(axis, {})
            for profile_a in profiles:
                val_a = getattr(profile_a, axis, None)
                opposites = opp_map.get(val_a, [])
                for profile_b in profiles:
                    if profile_b is profile_a:
                        continue
                    val_b = getattr(profile_b, axis, None)
                    if val_b in opposites:
                        # Check neither is already selected
                        if profile_a not in already_selected or profile_b not in already_selected:
                            return [profile_a, profile_b]
        return None

    async def _identify_fault_lines(
        self,
        motion: str,
        router: ModelRouter | None,
    ) -> list[str]:
        """
        Use the LLM to identify which fault lines the motion activates.
        Falls back to keyword heuristic if router is None.
        """
        if router is None:
            return self._heuristic_fault_lines(motion)

        try:
            response = await router.complete(
                messages=[{
                    "role": "user",
                    "content": (
                        f"Motion: {motion}\n\n"
                        f"Which of these fault lines does this motion activate? "
                        f"Return a JSON array of up to 4 strings from this list: "
                        f"{list(FAULT_LINE_AXES.keys())}. "
                        f"Return ONLY the JSON array, no other text."
                    )
                }],
                max_tokens=60,
            )
            import json
            fault_lines = json.loads(response)
            return [f for f in fault_lines if f in FAULT_LINE_AXES][:4]
        except Exception as e:
            logger.warning(f"LLM fault line detection failed: {e}. Using heuristic.")
            return self._heuristic_fault_lines(motion)

    def _heuristic_fault_lines(self, motion: str) -> list[str]:
        """Simple keyword-based fault line detection."""
        motion_lower = motion.lower()
        lines = []
        if any(w in motion_lower for w in ["property", "own", "wealth", "corporation", "capital"]):
            lines.append("ownership")
        if any(w in motion_lower for w in ["ai", "technology", "digital", "algorithm", "data"]):
            lines.append("AI_governance")
        if any(w in motion_lower for w in ["nation", "country", "sovereign", "state", "border"]):
            lines.append("nationalism")
        if any(w in motion_lower for w in ["god", "religion", "faith", "moral", "sacred"]):
            lines.append("religion")
        if any(w in motion_lower for w in ["equal", "justice", "poor", "rich", "class"]):
            lines.append("inequality")
        return lines[:4] or ["ethics"]
