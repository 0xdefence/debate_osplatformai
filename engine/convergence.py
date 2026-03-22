# engine/convergence.py
"""
Convergence detection for PhilosophySwarm debates.

Uses sentence embeddings to detect when philosophers are converging
toward agreement, then returns a destabilising prompt from the motions file.
"""

import logging
import random
import yaml
from pathlib import Path
from typing import Optional

from engine.constants import CONVERGENCE_THRESH, TOPICS_FILE
from engine.agent import ArgumentResponse

logger = logging.getLogger(__name__)


def _load_destabilisers() -> list[str]:
    with open(TOPICS_FILE) as f:
        data = yaml.safe_load(f)
    return data.get("destabilisers", [])


# Try to import sentence-transformers — degrade gracefully if not available
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDINGS_AVAILABLE = True
    logger.info("Convergence: sentence-transformers loaded (all-MiniLM-L6-v2)")
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    logger.warning("Convergence: sentence-transformers not available — using heuristic fallback")


class ConvergenceDetector:
    """
    Monitors debate arguments for convergence signals.

    Returns a destabilising prompt if convergence is detected,
    or None if the debate should continue normally.
    """

    def __init__(self, threshold: float = CONVERGENCE_THRESH):
        self.threshold = threshold
        self._destabilisers = _load_destabilisers()
        self._history: list[str] = []    # argument texts seen so far
        self._last_score: float = 0.0

    def check(self, recent_arguments: list[ArgumentResponse]) -> Optional[str]:
        """
        Check for convergence in recent_arguments.

        Args:
            recent_arguments: the last 4–6 ArgumentResponse objects

        Returns:
            A destabilising prompt string if convergence detected, else None
        """
        if len(recent_arguments) < 4:
            return None   # not enough history

        texts = [a.argument for a in recent_arguments[-4:]]

        if EMBEDDINGS_AVAILABLE:
            score = self._embedding_similarity(texts)
        else:
            score = self._heuristic_similarity(texts)

        self._last_score = score
        logger.debug(f"Convergence score: {score:.3f} (threshold: {self.threshold})")

        if score >= self.threshold:
            logger.info(f"Convergence detected (score={score:.3f}) — injecting destabiliser")
            return random.choice(self._destabilisers)
        return None

    @property
    def last_score(self) -> float:
        return self._last_score

    def _embedding_similarity(self, texts: list[str]) -> float:
        """Compute average pairwise cosine similarity of argument embeddings."""
        import numpy as np
        embeddings = _model.encode(texts, normalize_embeddings=True)
        sims = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                sims.append(sim)
        return sum(sims) / len(sims) if sims else 0.0

    def _heuristic_similarity(self, texts: list[str]) -> float:
        """
        Fallback heuristic: check if argument lengths are converging
        and look for repeated key terms. Rough proxy for real similarity.
        """
        lengths = [len(t) for t in texts]
        length_var = max(lengths) - min(lengths)
        length_score = max(0.0, 1.0 - (length_var / 300))

        # Check for shared distinctive words (very rough)
        word_sets = [set(t.lower().split()) - _STOPWORDS for t in texts]
        if len(word_sets) < 2:
            return length_score
        shared = word_sets[0].intersection(*word_sets[1:])
        word_score = min(1.0, len(shared) / 8)

        return (length_score + word_score) / 2


_STOPWORDS = {
    "the", "a", "an", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "not", "this", "that", "with", "be",
    "are", "was", "were", "have", "has", "had", "i", "we", "you",
    "they", "he", "she", "my", "our", "their", "which", "who",
}
