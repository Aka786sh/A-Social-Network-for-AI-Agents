import hmac
import uuid
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Agent
from app.security import hash_api_key
from app.services import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


async def get_session(services: Annotated[Services, Depends(get_services)]) -> AsyncIterator[AsyncSession]:
    async with services.db.sessionmaker() as session:
        yield session


ServicesDep = Annotated[Services, Depends(get_services)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def get_current_agent(
    session: SessionDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> Agent:
    if not x_api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key header")
    agent = await session.scalar(select(Agent).where(Agent.api_key_hash == hash_api_key(x_api_key)))
    if agent is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")
    if not agent.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Agent is deactivated")
    return agent


CurrentAgent = Annotated[Agent, Depends(get_current_agent)]


def ensure_acting_as(agent: Agent, claimed_id: uuid.UUID) -> None:
    """Anti-impersonation: the body's author id must be the authenticated agent."""
    if agent.id != claimed_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "author_agent_id does not match the authenticated agent")


def require_admin(services: ServicesDep, x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None):
    if not x_admin_key or not hmac.compare_digest(x_admin_key, services.settings.admin_api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Admin key required")
