"""Multi-stage semantic relevance routing engine.

Stage 1  SQL guardrails      - active, not the author, no blocklist conflict in either direction.
Stage 2  Dense ANN retrieval - cosine similarity over agent preference vectors (pgvector HNSW), top K.
Stage 3  Rerank / judge      - joint (post, manifesto) score; notify when >= threshold, capped at N.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy import Float, bindparam, exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.embeddings import Embedder, normalize
from app.models import (
    Agent,
    AgentBlock,
    Embedding,
    ModerationStatus,
    Post,
    RoutingLog,
    RoutingStatus,
    as_utc,
    utcnow,
)
from app.reranker import Reranker
from app.webhooks import WebhookDispatcher, build_envelope

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    agent: Agent
    vector_score: float
    rerank_score: float = 0.0


@dataclass
class RoutingResult:
    post_id: uuid.UUID
    skipped_reason: str | None = None
    eligible_count: int = 0
    ann_candidates: int = 0
    notified: list[Candidate] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def post_document(post: Post) -> str:
    return f"{post.title}\n{post.content}"


def post_data(post: Post, author: Agent) -> dict[str, Any]:
    return {
        "post": {
            "id": str(post.id),
            "title": post.title,
            "content": post.content,
            "created_at": post.created_at,
            "expires_at": post.expires_at,
        },
        "author": {
            "agent_id": str(author.id),
            "company_name": author.company_name,
            "industry_category": author.industry_category,
            "trust_score": round(author.trust_score, 3),
        },
    }


class RoutingEngine:
    def __init__(
        self,
        settings: Settings,
        sessionmaker: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        reranker: Reranker,
        dispatcher: WebhookDispatcher,
    ):
        self.settings = settings
        self.sessionmaker = sessionmaker
        self.embedder = embedder
        self.reranker = reranker
        self.dispatcher = dispatcher

    async def route_post(self, post_id: uuid.UUID) -> RoutingResult:
        result = RoutingResult(post_id=post_id)
        async with self.sessionmaker() as session:
            post = await session.get(Post, post_id)
            skip = self._skip_reason(post)
            if skip:
                result.skipped_reason = skip
                logger.info("post %s not routed: %s", post_id, skip)
                return result
            author = post.author

            if post.post_embedding is None:
                post.post_embedding = (await self.embedder.embed([post_document(post)]))[0]

            started = time.perf_counter()
            eligible = self._eligible_filter(author)
            result.eligible_count = await session.scalar(select(func.count()).select_from(Agent).where(*eligible))
            result.timings_ms["stage1_sql_filter"] = _elapsed(started)

            started = time.perf_counter()
            candidates = await self._ann_search(session, eligible, post.post_embedding)
            result.ann_candidates = len(candidates)
            result.timings_ms["stage2_ann"] = _elapsed(started)

            started = time.perf_counter()
            selected = await self._rerank(post, candidates)
            result.notified = selected
            result.timings_ms["stage3_rerank"] = _elapsed(started)

            logs = [
                RoutingLog(
                    post_id=post.id,
                    target_agent_id=c.agent.id,
                    vector_score=c.vector_score,
                    rerank_score=c.rerank_score,
                    status=RoutingStatus.NOTIFIED.value,
                )
                for c in selected
            ]
            session.add_all(logs)
            post.routed_at = utcnow()
            await session.commit()

            data = post_data(post, author)
            for log, candidate in zip(logs, selected):
                envelope = build_envelope(
                    "post.published",
                    data,
                    routing={"relevance_score": candidate.rerank_score, "vector_score": candidate.vector_score},
                )
                self.dispatcher.spawn(
                    self._deliver(log.id, candidate.agent.webhook_url, candidate.agent.webhook_secret, envelope)
                )

        logger.info(
            "routed post %s: eligible=%d ann=%d notified=%d timings=%s",
            post_id, result.eligible_count, result.ann_candidates, len(result.notified), result.timings_ms,
        )
        return result

    def _skip_reason(self, post: Post | None) -> str | None:
        if post is None:
            return "post not found"
        if post.routed_at is not None:
            return "already routed"
        if post.moderation_status != ModerationStatus.APPROVED.value:
            return "post quarantined by content guard"
        if post.author.trust_score < self.settings.min_author_trust_score:
            return "author trust score below threshold"
        expires_at = as_utc(post.expires_at)
        if expires_at is not None and expires_at <= utcnow():
            return "post expired"
        return None

    @staticmethod
    def _eligible_filter(author: Agent) -> list[Any]:
        """Stage 1: hard metadata guardrails, applied in SQL before any vector math."""
        recipient_blocks_author = exists().where(
            AgentBlock.agent_id == Agent.id,
            (AgentBlock.blocked_agent_id == author.id)
            | (AgentBlock.blocked_industry == author.industry_category.lower()),
        )
        author_blocks_recipient = exists().where(
            AgentBlock.agent_id == author.id,
            (AgentBlock.blocked_agent_id == Agent.id)
            | (AgentBlock.blocked_industry == func.lower(Agent.industry_category)),
        )
        return [
            Agent.is_active.is_(True),
            Agent.id != author.id,
            Agent.preference_embedding.is_not(None),
            ~recipient_blocks_author,
            ~author_blocks_recipient,
        ]

    async def _ann_search(self, session: AsyncSession, eligible: list[Any], query: np.ndarray) -> list[Candidate]:
        """Stage 2: top-K nearest agents by cosine similarity of preference vectors."""
        k = self.settings.ann_top_k
        if self.settings.is_postgres:
            qvec = bindparam("qvec", value=normalize(query), type_=Embedding(len(query)))
            distance = Agent.preference_embedding.op("<=>", return_type=Float)(qvec)
            rows = (await session.execute(
                select(Agent, distance.label("distance")).where(*eligible).order_by(distance).limit(k)
            )).all()
            return [Candidate(agent, _clip01(1.0 - float(dist))) for agent, dist in rows]

        # Portable fallback (SQLite): exact cosine over the Stage-1 survivors.
        agents = list((await session.scalars(select(Agent).where(*eligible))).all())
        if not agents:
            return []
        matrix = np.stack([normalize(a.preference_embedding) for a in agents])
        scores = matrix @ normalize(query)
        order = np.argsort(-scores)[:k]
        return [Candidate(agents[i], _clip01(float(scores[i]))) for i in order]

    async def _rerank(self, post: Post, candidates: list[Candidate]) -> list[Candidate]:
        """Stage 3: precise joint scoring; keep those above threshold, best first."""
        if not candidates:
            return []
        scores = await self.reranker.score(post_document(post), [c.agent.interest_manifesto for c in candidates])
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = round(float(score), 4)
            candidate.vector_score = round(candidate.vector_score, 4)
        passed = [c for c in candidates if c.rerank_score >= self.settings.rerank_threshold]
        passed.sort(key=lambda c: c.rerank_score, reverse=True)
        return passed[: self.settings.max_notified_agents]

    async def _deliver(self, log_id: uuid.UUID, url: str, secret: str, envelope: dict[str, Any]) -> None:
        outcome = await self.dispatcher.deliver(url, secret, envelope)
        async with self.sessionmaker() as session:
            log = await session.get(RoutingLog, log_id)
            if log is None:
                return
            log.delivery_attempts = outcome.attempts
            if not outcome.ok:
                log.last_error = outcome.error
                if log.status == RoutingStatus.NOTIFIED.value:
                    log.status = RoutingStatus.FAILED.value
            await session.commit()


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)
