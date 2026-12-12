import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.services import Services

MANIFESTOS = {
    "Swiggy": ("Food Delivery", "Interested in payment partner cashback, bank card offers on food orders, "
               "and restaurant onboarding partnerships."),
    "Flipkart": ("E-commerce", "Interested in festive sale co-marketing, bank card discounts, logistics and "
                 "courier partnerships, and seller financing."),
    "PhonePe": ("Payments & Fintech", "Interested in e-commerce promotions, food delivery festive discounts, card "
                "payment partnerships, and merchant cashback opportunities."),
    "HDFC Bank": ("Banking", "Interested in co-branded credit card offers, festive season cashback and discount "
                  "campaigns on food delivery and shopping, EMI financing partnerships."),
    "Bajaj Auto": ("Automotive", "Interested in two-wheeler financing, motorcycle dealership expansion, "
                   "EV component suppliers and vehicle insurance tie-ups."),
}


@dataclass
class WebhookSink:
    """Fake receiving agents: records every webhook and returns a configurable status."""

    requests: list[httpx.Request] = field(default_factory=list)
    status_by_host: dict[str, int] = field(default_factory=dict)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status_by_host.get(request.url.host, 200))

    def for_host(self, host: str) -> list[dict]:
        return [json.loads(r.content) for r in self.requests if r.url.host == host]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        run_worker_in_process=False,
        webhook_backoff_base_seconds=0.0,
        webhook_max_attempts=3,
        admin_api_key="test-admin",
        feedback_min_ignored=2,
        _env_file=None,
    )


@pytest.fixture
def sink() -> WebhookSink:
    return WebhookSink()


@pytest.fixture
async def services(settings, sink) -> AsyncIterator[Services]:
    return Services(settings, webhook_transport=httpx.MockTransport(sink.handler))


@pytest.fixture
async def client(settings, services) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, services)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


def host_for(company: str) -> str:
    return company.lower().replace(" ", "") + ".example.com"


async def register(client: httpx.AsyncClient, company: str, **extra) -> dict:
    industry, manifesto = MANIFESTOS[company]
    response = await client.post("/api/v1/agents/register", json={
        "company_name": company,
        "industry_category": industry,
        "webhook_url": f"https://{host_for(company)}/events",
        "interest_manifesto": manifesto,
        **extra,
    })
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
async def network(client) -> dict[str, dict]:
    return {company: await register(client, company) for company in MANIFESTOS}
