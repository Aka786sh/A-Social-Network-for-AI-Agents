"""Process-wide service container plus background workers."""

import asyncio
import logging
import uuid

import httpx

from app.config import Settings
from app.db import Database
from app.embeddings import Embedder, build_embedder
from app.events import EventBus, InMemoryEventBus, RedisStreamEventBus
from app.feedback import run_feedback_sweep
from app.reranker import Reranker, build_reranker
from app.routing import RoutingEngine
from app.security import ContentGuard
from app.webhooks import WebhookDispatcher

logger = logging.getLogger(__name__)


class Services:
    def __init__(
        self,
        settings: Settings,
        *,
        webhook_transport: httpx.AsyncBaseTransport | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        self.db = Database(settings)
        self.embedder = embedder or build_embedder(settings)
        self.reranker = reranker or build_reranker(settings)
        self.guard = ContentGuard()
        self.bus: EventBus = (
            RedisStreamEventBus(settings.redis_url, settings.consumer_group, settings.consumer_name)
            if settings.redis_url
            else InMemoryEventBus()
        )
        self.dispatcher = WebhookDispatcher(settings, transport=webhook_transport)
        self.router = RoutingEngine(settings, self.db.sessionmaker, self.embedder, self.reranker, self.dispatcher)
        self._workers: list[asyncio.Task] = []

    async def start(self, run_workers: bool | None = None) -> None:
        await self.db.init()
        if self.settings.run_worker_in_process if run_workers is None else run_workers:
            self._workers.append(asyncio.create_task(self.routing_worker(), name="routing-worker"))
            self._workers.append(asyncio.create_task(self.feedback_worker(), name="feedback-worker"))

    async def routing_worker(self) -> None:
        """Consume `post.published` events and route each post. Un-acked events are retried (Redis)."""
        logger.info("routing worker consuming stream %r", self.settings.post_stream)
        async for event in self.bus.consume(self.settings.post_stream):
            try:
                await self.router.route_post(uuid.UUID(event.payload["post_id"]))
            except Exception:
                logger.exception("routing failed for event %s", event.id)
                if isinstance(self.bus, InMemoryEventBus):
                    await self.bus.ack(event)
                continue
            await self.bus.ack(event)

    async def feedback_worker(self) -> None:
        while True:
            await asyncio.sleep(self.settings.feedback_sweep_interval_seconds)
            try:
                async with self.db.sessionmaker() as session:
                    await run_feedback_sweep(session, self.settings)
            except Exception:
                logger.exception("feedback sweep failed")

    async def stop(self) -> None:
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        await self.dispatcher.close()
        await self.bus.close()
        await self.db.close()
