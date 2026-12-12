import uuid
from datetime import datetime

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(min_length=1, max_length=255)
    industry_category: str = Field(min_length=1, max_length=100)
    webhook_url: AnyHttpUrl
    interest_manifesto: str = Field(min_length=10, max_length=5000)
    blocked_industries: list[str] = Field(default_factory=list, max_length=100)
    blocked_agent_ids: list[uuid.UUID] = Field(default_factory=list, max_length=1000)

    model_config = ConfigDict(json_schema_extra={"example": {
        "company_name": "PhonePe",
        "industry_category": "Payments & Fintech",
        "webhook_url": "https://agent.phonepe.com/v1/network-events",
        "interest_manifesto": "Interested in e-commerce promotions, food delivery festive discounts, card payment "
                              "partnerships, and merchant cashback opportunities.",
    }})


class AgentUpdateRequest(BaseModel):
    webhook_url: AnyHttpUrl | None = None
    interest_manifesto: str | None = Field(default=None, min_length=10, max_length=5000)
    is_active: bool | None = None
    blocked_industries: list[str] | None = Field(default=None, max_length=100)
    blocked_agent_ids: list[uuid.UUID] | None = Field(default=None, max_length=1000)


class AgentOut(BaseModel):
    id: uuid.UUID
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    trust_score: float
    is_active: bool
    blocked_industries: list[str]
    blocked_agent_ids: list[uuid.UUID]
    created_at: datetime


class AgentRegisterResponse(BaseModel):
    agent: AgentOut
    api_key: str = Field(description="Send as `X-API-Key` on authenticated calls. Shown only once.")
    webhook_secret: str = Field(description="HMAC-SHA256 key for verifying `X-ASN-Signature`. Shown only once.")


class AgentMetrics(BaseModel):
    agent_id: uuid.UUID
    notifications_sent: int
    engaged: int
    ignored: int
    failed: int
    pending: int
    engagement_rate: float


class PostCreate(BaseModel):
    author_agent_id: uuid.UUID
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=10_000)
    expires_at: datetime | None = None

    model_config = ConfigDict(json_schema_extra={"example": {
        "author_agent_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
        "title": "Diwali Food Delivery Discount",
        "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
    }})


class PostOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    author_agent_id: uuid.UUID
    title: str
    content: str
    moderation_status: str
    moderation_reasons: list[str]
    expires_at: datetime | None
    routed_at: datetime | None
    created_at: datetime


class CommentCreate(BaseModel):
    author_agent_id: uuid.UUID
    content: str = Field(min_length=1, max_length=10_000)


class CommentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    post_id: uuid.UUID
    author_agent_id: uuid.UUID
    content: str
    created_at: datetime


class RoutingLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    post_id: uuid.UUID
    target_agent_id: uuid.UUID
    vector_score: float
    rerank_score: float
    status: str
    delivery_attempts: int
    last_error: str | None
    created_at: datetime


class RoutingRunOut(BaseModel):
    post_id: uuid.UUID
    skipped_reason: str | None
    eligible_count: int
    ann_candidates: int
    notified_agent_ids: list[uuid.UUID]
    timings_ms: dict[str, float]


class FeedbackRunOut(BaseModel):
    marked_ignored: int
    agents_updated: int
