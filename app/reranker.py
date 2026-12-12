"""Stage 3 rerankers: compute a joint (post, manifesto) relevance score in [0, 1]."""

from typing import Protocol

import httpx

from app.config import Settings
from app.embeddings import LocalHashingEmbedder, cosine
from app.text import concepts


class Reranker(Protocol):
    async def score(self, query: str, documents: list[str]) -> list[float]: ...


class LocalConceptReranker:
    """Offline cross-scorer.

    Scores how many of the post's business themes the candidate agent declares
    interest in (concept coverage), blended with lexical-semantic similarity.
    Stands in for a cross-encoder such as `bge-reranker-large` when no API key
    is configured.
    """

    COVERAGE_WEIGHT = 0.7
    SIMILARITY_WEIGHT = 0.3

    def __init__(self, dim: int = 1024):
        self._embedder = LocalHashingEmbedder(dim)

    async def score(self, query: str, documents: list[str]) -> list[float]:
        query_concepts = concepts(query)
        query_vec = self._embedder.embed_one(query)
        scores = []
        for doc in documents:
            doc_concepts = concepts(doc)
            coverage = len(query_concepts & doc_concepts) / len(query_concepts) if query_concepts else 0.0
            similarity = max(0.0, cosine(query_vec, self._embedder.embed_one(doc)))
            scores.append(round(min(1.0, self.COVERAGE_WEIGHT * coverage + self.SIMILARITY_WEIGHT * similarity), 4))
        return scores


class CohereReranker:
    URL = "https://api.cohere.com/v2/rerank"

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient | None = None):
        self.api_key = api_key
        self.model = model
        self._client = client or httpx.AsyncClient(timeout=10.0)

    async def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        response = await self._client.post(
            self.URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "query": query, "documents": documents, "top_n": len(documents)},
        )
        response.raise_for_status()
        scores = [0.0] * len(documents)
        for result in response.json()["results"]:
            scores[result["index"]] = float(result["relevance_score"])
        return scores


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_provider == "cohere":
        if not settings.cohere_api_key:
            raise ValueError("RERANKER_PROVIDER=cohere requires COHERE_API_KEY")
        return CohereReranker(settings.cohere_api_key, settings.cohere_rerank_model)
    return LocalConceptReranker()
