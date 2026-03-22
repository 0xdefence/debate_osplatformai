# knowledge/embedder.py
"""
ClaimEmbedder — produces semantic embeddings for claims and arguments.

Used for:
- Graph node similarity search
- Convergence detection (replaces basic cosine in Phase 3)
- Agent memory retrieval
"""

import logging
import numpy as np
from functools import lru_cache

logger = logging.getLogger(__name__)

# Try sentence-transformers first; fall back to a hash-based mock for testing
try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDINGS_AVAILABLE = True
    EMBEDDING_DIM = 384
    logger.info("ClaimEmbedder: sentence-transformers loaded")
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    EMBEDDING_DIM = 64
    logger.warning("ClaimEmbedder: sentence-transformers not available — using hash mock")


class ClaimEmbedder:
    """Produces normalised float embeddings for text claims."""

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string. Returns shape (EMBEDDING_DIM,)."""
        if EMBEDDINGS_AVAILABLE:
            vec = _model.encode(text, normalize_embeddings=True)
            return vec.astype(np.float32)
        else:
            return self._mock_embed(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts. Returns shape (N, EMBEDDING_DIM)."""
        if EMBEDDINGS_AVAILABLE:
            return _model.encode(texts, normalize_embeddings=True).astype(np.float32)
        return np.stack([self._mock_embed(t) for t in texts])

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two embeddings."""
        return float(np.dot(a, b))

    def _mock_embed(self, text: str) -> np.ndarray:
        """Deterministic hash-based mock for testing without GPU/model."""
        rng = np.random.default_rng(hash(text) % (2**32))
        vec = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        return vec / np.linalg.norm(vec)


# Singleton
_embedder: ClaimEmbedder | None = None

def get_embedder() -> ClaimEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = ClaimEmbedder()
    return _embedder
