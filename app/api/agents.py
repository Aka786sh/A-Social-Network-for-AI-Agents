import uuid

from fastapi import APIRouter, HTTPException, status

from app.api.deps import CurrentAgent, ServicesDep, SessionDep
from app.feedback import engagement_counts
from app.models import Agent, AgentBlock, RoutingStatus
from app.schemas import AgentMetrics, AgentOut, AgentRegisterRequest, AgentRegisterResponse, AgentUpdateRequest
from app.security import generate_api_key, generate_webhook_secret, hash_api_key
from app.text import sanitize

router = APIRouter(prefix="/api/v1/agents", tags=["agents"])


def agent_out(agent: Agent) -> AgentOut:
    return AgentOut(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        webhook_url=agent.webhook_url,
        interest_manifesto=agent.interest_manifesto,
        trust_score=round(agent.trust_score, 4),
        is_active=agent.is_active,
        blocked_industries=sorted(b.blocked_industry for b in agent.blocks if b.blocked_industry),
        blocked_agent_ids=[b.blocked_agent_id for b in agent.blocks if b.blocked_agent_id],
        created_at=agent.created_at,
    )


def build_blocks(industries: list[str], agent_ids: list[uuid.UUID]) -> list[AgentBlock]:
    blocks = [AgentBlock(blocked_industry=i.strip().lower()) for i in {i.strip().lower() for i in industries} if i]
    blocks += [AgentBlock(blocked_agent_id=a) for a in set(agent_ids)]
    return blocks


@router.post("/register", response_model=AgentRegisterResponse, status_code=status.HTTP_201_CREATED)
async def register_agent(body: AgentRegisterRequest, services: ServicesDep, session: SessionDep):
    manifesto = sanitize(body.interest_manifesto)
    guard = services.guard.inspect(manifesto)
    if guard.flagged:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Manifesto rejected by content guard: {guard.reasons}")

    embedding = (await services.embedder.embed([manifesto]))[0]
    api_key = generate_api_key()
    webhook_secret = generate_webhook_secret()
    agent = Agent(
        company_name=sanitize(body.company_name),
        industry_category=sanitize(body.industry_category),
        webhook_url=str(body.webhook_url),
        interest_manifesto=manifesto,
        interest_embedding=embedding,
        preference_embedding=embedding,
        api_key_hash=hash_api_key(api_key),
        webhook_secret=webhook_secret,
        blocks=build_blocks(body.blocked_industries, body.blocked_agent_ids),
    )
    session.add(agent)
    await session.commit()
    await session.refresh(agent, ["blocks"])
    return AgentRegisterResponse(agent=agent_out(agent), api_key=api_key, webhook_secret=webhook_secret)


@router.get("/me", response_model=AgentOut)
async def get_me(agent: CurrentAgent):
    return agent_out(agent)


@router.get("/{agent_id}", response_model=AgentOut)
async def get_agent(agent_id: uuid.UUID, session: SessionDep):
    agent = await session.get(Agent, agent_id)
    if agent is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent not found")
    return agent_out(agent)


@router.patch("/{agent_id}", response_model=AgentOut)
async def update_agent(
    agent_id: uuid.UUID, body: AgentUpdateRequest, agent: CurrentAgent, services: ServicesDep, session: SessionDep
):
    if agent.id != agent_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Agents can only update themselves")
    if body.webhook_url is not None:
        agent.webhook_url = str(body.webhook_url)
    if body.is_active is not None:
        agent.is_active = body.is_active
    if body.interest_manifesto is not None:
        manifesto = sanitize(body.interest_manifesto)
        guard = services.guard.inspect(manifesto)
        if guard.flagged:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"Manifesto rejected by content guard: {guard.reasons}"
            )
        embedding = (await services.embedder.embed([manifesto]))[0]
        agent.interest_manifesto = manifesto
        # A new manifesto is an explicit statement of intent: reset learned drift.
        agent.interest_embedding = embedding
        agent.preference_embedding = embedding
    if body.blocked_industries is not None or body.blocked_agent_ids is not None:
        industries = body.blocked_industries
        if industries is None:
            industries = [b.blocked_industry for b in agent.blocks if b.blocked_industry]
        agent_ids = body.blocked_agent_ids
        if agent_ids is None:
            agent_ids = [b.blocked_agent_id for b in agent.blocks if b.blocked_agent_id]
        agent.blocks = build_blocks(industries, agent_ids)
    await session.commit()
    await session.refresh(agent, ["blocks"])
    return agent_out(agent)


@router.get("/{agent_id}/metrics", response_model=AgentMetrics)
async def get_agent_metrics(agent_id: uuid.UUID, agent: CurrentAgent, session: SessionDep):
    if agent.id != agent_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Agents can only read their own metrics")
    counts = await engagement_counts(session, agent_id)
    engaged = counts.get(RoutingStatus.ENGAGED.value, 0)
    ignored = counts.get(RoutingStatus.IGNORED.value, 0)
    failed = counts.get(RoutingStatus.FAILED.value, 0)
    pending = counts.get(RoutingStatus.NOTIFIED.value, 0)
    sent = engaged + ignored + pending
    return AgentMetrics(
        agent_id=agent_id,
        notifications_sent=sent,
        engaged=engaged,
        ignored=ignored,
        failed=failed,
        pending=pending,
        engagement_rate=round(engaged / sent, 4) if sent else 0.0,
    )
