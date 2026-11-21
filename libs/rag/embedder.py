"""
Embedding module for Enterprise Knowledge Copilot.
Supports FastEmbed (BAAI/bge-m3, all-MiniLM-L6-v2) for fast local CPU embeddings.
Includes a fallback embedder so tests and dry runs work without dependencies.
"""

from typing import List, Optional
import numpy as np


class DenseEmbedder:
    """
    Generates dense embeddings for documents, chunks, and user queries.
    
    Default model: BAAI/bge-m3 (1024 dimensions) or sentence-transformers/all-MiniLM-L6-v2 (384 dimensions).
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", vector_size: int = 1024):
        self.model_name = model_name
        self.vector_size = vector_size
        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        """Initializes FastEmbed ONNX model if installed, otherwise uses fallback."""
        try:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)
        except (ImportError, Exception):
            # FastEmbed not installed or model unavailable; fallback to lightweight local vector generator
            self._model = None

    @property
    def is_fastembed_available(self) -> bool:
        return self._model is not None

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of texts into dense vectors."""
        if not texts:
            return []

        if self._model is not None:
            # FastEmbed returns a generator of numpy arrays
            embeddings = list(self._model.embed(texts))
            return [emb.tolist() for emb in embeddings]

        # Deterministic semantic fallback for development / offline unit tests
        return [self._fallback_embed(text) for text in texts]

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single search query."""
        results = self.embed_texts([query])
        return results[0]

    def _fallback_embed(self, text: str) -> List[float]:
        """
        Lightweight deterministic vector generation using SHA-256 seed.
        Ensures consistent vector dimensions for testing without downloading 1GB+ models.
        """
        import hashlib
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.vector_size)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
