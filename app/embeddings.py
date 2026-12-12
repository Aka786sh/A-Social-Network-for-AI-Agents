"""Embedding providers used by Stage 2 (dense ANN retrieval)."""

import hashlib
from typing import Protocol

import httpx
import numpy as np

from app.config import Settings
from app.text import concepts, tokenize


def normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(normalize(a), normalize(b)))


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[np.ndarray]: ...


class LocalHashingEmbedder:
    """Deterministic, dependency-free embedder for development and tests.

    Uses the hashing trick over unigrams/bigrams plus heavily weighted business
    concept features, so semantically related posts land close together even
    without shared keywords. Swap for `OpenAIEmbedder` in production.
    """

    CONCEPT_WEIGHT = 3.0

    def __init__(self, dim: int):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feature in features:
            idx, sign = self._bucket(f"tok:{feature}")
            vec[idx] += sign
        for concept in concepts(text):
            idx, sign = self._bucket(f"concept:{concept}")
            vec[idx] += sign * self.CONCEPT_WEIGHT
        return normalize(vec)

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed_one(t) for t in texts]


class OpenAIEmbedder:
    """OpenAI `text-embedding-3-small` (1536 dims by default)."""

    URL = "https://api.openai.com/v1/embeddings"

    def __init__(self, api_key: str, model: str, dim: int, client: httpx.AsyncClient | None = None):
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self._client = client or httpx.AsyncClient(timeout=10.0)

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        response = await self._client.post(
            self.URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts, "dimensions": self.dim},
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [normalize(np.asarray(item["embedding"], dtype=np.float32)) for item in data]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
        return OpenAIEmbedder(settings.openai_api_key, settings.openai_embedding_model, settings.embedding_dim)
    return LocalHashingEmbedder(settings.embedding_dim)
