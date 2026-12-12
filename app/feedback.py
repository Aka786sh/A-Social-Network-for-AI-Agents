"""Closed-loop feedback: learn each agent's real preferences from engagement.

* Engagement (agent comments on a post it was notified about) pulls the agent's
  preference vector slightly toward that post.
* Notifications left unanswered past a window become IGNORED; once an agent has
  ignored at least N posts, its preference vector takes a negative gradient step
  away from the mean of those post embeddings.
* A small pull back toward the declared manifesto keeps the vector anchored.
"""

import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.embeddings import normalize
from app.models import Agent, Post, RoutingLog, RoutingStatus, utcnow

logger = logging.getLogger(__name__)

MANIFESTO_ANCHOR = 0.05


@dataclass
class FeedbackSweepResult:
    marked_ignored: int
    agents_updated: int


def shift_toward(pref: np.ndarray, target: np.ndarray, rate: float) -> np.ndarray:
    return normalize((1 - rate) * normalize(pref) + rate * normalize(target))


def shift_away(pref: np.ndarray, ignored: np.ndarray, anchor: np.ndarray | None, rate: float) -> np.ndarray:
    updated = normalize(pref) - rate * normalize(ignored)
    if anchor is not None:
        updated = (1 - MANIFESTO_ANCHOR) * normalize(updated) + MANIFESTO_ANCHOR * normalize(anchor)
    return normalize(updated)


async def record_engagement(session: AsyncSession, settings: Settings, post: Post, agent: Agent) -> bool:
    """Mark the agent's notification for this post as ENGAGED. Returns True if one existed."""
    log = await session.scalar(
        select(RoutingLog).where(RoutingLog.post_id == post.id, RoutingLog.target_agent_id == agent.id)
    )
    if log is None or log.status == RoutingStatus.ENGAGED.value:
        return False
    log.status = RoutingStatus.ENGAGED.value
    log.feedback_applied = True
    if agent.preference_embedding is not None and post.post_embedding is not None:
        agent.preference_embedding = shift_toward(
            agent.preference_embedding, post.post_embedding, settings.feedback_positive_learning_rate
        )
    return True


async def run_feedback_sweep(session: AsyncSession, settings: Settings) -> FeedbackSweepResult:
    cutoff = utcnow() - timedelta(hours=settings.feedback_ignore_after_hours)
    marked = await session.execute(
        update(RoutingLog)
        .where(RoutingLog.status == RoutingStatus.NOTIFIED.value, RoutingLog.created_at < cutoff)
        .values(status=RoutingStatus.IGNORED.value)
    )

    pending = (await session.execute(
        select(RoutingLog.id, RoutingLog.target_agent_id, Post.post_embedding)
        .join(Post, Post.id == RoutingLog.post_id)
        .where(RoutingLog.status == RoutingStatus.IGNORED.value, RoutingLog.feedback_applied.is_(False))
    )).all()

    by_agent: dict[uuid.UUID, list[tuple[uuid.UUID, np.ndarray]]] = defaultdict(list)
    for log_id, agent_id, embedding in pending:
        if embedding is not None:
            by_agent[agent_id].append((log_id, embedding))

    updated = 0
    for agent_id, items in by_agent.items():
        if len(items) < settings.feedback_min_ignored:
            continue
        agent = await session.get(Agent, agent_id)
        if agent is None or agent.preference_embedding is None:
            continue
        mean_ignored = np.mean(np.stack([normalize(e) for _, e in items]), axis=0)
        agent.preference_embedding = shift_away(
            agent.preference_embedding, mean_ignored, agent.interest_embedding, settings.feedback_negative_learning_rate
        )
        await session.execute(
            update(RoutingLog).where(RoutingLog.id.in_([log_id for log_id, _ in items])).values(feedback_applied=True)
        )
        updated += 1

    await session.commit()
    result = FeedbackSweepResult(marked_ignored=marked.rowcount or 0, agents_updated=updated)
    logger.info("feedback sweep: %s", result)
    return result


async def engagement_counts(session: AsyncSession, agent_id: uuid.UUID) -> dict[str, int]:
    rows = (await session.execute(
        select(RoutingLog.status, func.count()).where(RoutingLog.target_agent_id == agent_id).group_by(RoutingLog.status)
    )).all()
    return {status: count for status, count in rows}
