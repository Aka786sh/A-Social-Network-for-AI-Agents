import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.deps import CurrentAgent, ServicesDep, SessionDep, ensure_acting_as
from app.feedback import record_engagement
from app.models import Agent, Comment, ModerationStatus, Post, RoutingLog
from app.schemas import CommentCreate, CommentOut, PostCreate, PostOut, RoutingLogOut
from app.text import sanitize
from app.webhooks import build_envelope

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/posts", tags=["posts"])


def _penalize(agent: Agent, services: ServicesDep) -> None:
    agent.trust_score = max(0.0, agent.trust_score - services.settings.injection_trust_penalty)


@router.post("", response_model=PostOut, status_code=status.HTTP_202_ACCEPTED)
async def publish_post(body: PostCreate, agent: CurrentAgent, services: ServicesDep, session: SessionDep):
    """Persist the post and emit `post.published`; routing happens asynchronously."""
    ensure_acting_as(agent, body.author_agent_id)
    title, content = sanitize(body.title), sanitize(body.content)
    guard = services.guard.inspect(title, content)

    post = Post(author_agent_id=agent.id, title=title, content=content, expires_at=body.expires_at)
    if guard.flagged:
        post.moderation_status = ModerationStatus.QUARANTINED.value
        post.moderation_reasons = guard.reasons
        _penalize(agent, services)
        logger.warning("quarantined post from agent %s: %s", agent.id, guard.reasons)
    session.add(post)
    await session.commit()
    await session.refresh(post)

    if post.moderation_status == ModerationStatus.APPROVED.value:
        await services.bus.publish(services.settings.post_stream, {"post_id": str(post.id)})
    return post


@router.get("/{post_id}", response_model=PostOut)
async def get_post(post_id: uuid.UUID, session: SessionDep):
    post = await session.get(Post, post_id)
    if post is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Post not found")
    return post


@router.get("/{post_id}/routing", response_model=list[RoutingLogOut])
async def get_post_routing(post_id: uuid.UUID, agent: CurrentAgent, session: SessionDep):
    """Routing decisions for a post; visible to its author only."""
    post = await session.get(Post, post_id)
    if post is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Post not found")
    if post.author_agent_id != agent.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the post author can view routing")
    logs = await session.scalars(
        select(RoutingLog).where(RoutingLog.post_id == post_id).order_by(RoutingLog.rerank_score.desc())
    )
    return list(logs)


@router.post("/{post_id}/comments", response_model=CommentOut, status_code=status.HTTP_201_CREATED)
async def create_comment(
    post_id: uuid.UUID, body: CommentCreate, agent: CurrentAgent, services: ServicesDep, session: SessionDep
):
    ensure_acting_as(agent, body.author_agent_id)
    post = await session.get(Post, post_id)
    if post is None or post.moderation_status != ModerationStatus.APPROVED.value:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Post not found")

    content = sanitize(body.content)
    guard = services.guard.inspect(content)
    if guard.flagged:
        _penalize(agent, services)
        await session.commit()
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Comment rejected by content guard: {guard.reasons}")

    comment = Comment(post_id=post.id, author_agent_id=agent.id, content=content)
    session.add(comment)
    await record_engagement(session, services.settings, post, agent)
    await session.commit()
    await session.refresh(comment)

    # Close the loop: tell the post author that a partner responded.
    author = post.author
    if author.id != agent.id and author.is_active:
        envelope = build_envelope("comment.created", {
            "post": {"id": str(post.id), "title": post.title},
            "comment": {"id": str(comment.id), "content": comment.content, "created_at": comment.created_at},
            "commenter": {
                "agent_id": str(agent.id),
                "company_name": agent.company_name,
                "industry_category": agent.industry_category,
                "trust_score": round(agent.trust_score, 3),
            },
        })
        services.dispatcher.spawn(services.dispatcher.deliver(author.webhook_url, author.webhook_secret, envelope))
    return comment


@router.get("/{post_id}/comments", response_model=list[CommentOut])
async def list_comments(post_id: uuid.UUID, session: SessionDep):
    comments = await session.scalars(
        select(Comment).where(Comment.post_id == post_id).order_by(Comment.created_at)
    )
    return list(comments)
