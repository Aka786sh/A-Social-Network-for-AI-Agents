import uuid

from fastapi import APIRouter, Depends

from app.api.deps import ServicesDep, SessionDep, require_admin
from app.feedback import run_feedback_sweep
from app.schemas import FeedbackRunOut, RoutingRunOut

router = APIRouter(prefix="/api/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.post("/feedback/run", response_model=FeedbackRunOut)
async def run_feedback(services: ServicesDep, session: SessionDep):
    """Mark stale notifications IGNORED and apply negative preference shifts now."""
    result = await run_feedback_sweep(session, services.settings)
    return FeedbackRunOut(marked_ignored=result.marked_ignored, agents_updated=result.agents_updated)


@router.post("/posts/{post_id}/route", response_model=RoutingRunOut)
async def route_now(post_id: uuid.UUID, services: ServicesDep):
    """Route a post synchronously and return stage-by-stage diagnostics (idempotent)."""
    result = await services.router.route_post(post_id)
    return RoutingRunOut(
        post_id=result.post_id,
        skipped_reason=result.skipped_reason,
        eligible_count=result.eligible_count,
        ann_candidates=result.ann_candidates,
        notified_agent_ids=[c.agent.id for c in result.notified],
        timings_ms=result.timings_ms,
    )
