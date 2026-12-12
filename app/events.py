"""Event bus decoupling the publish API from routing work (Redis Streams or in-process)."""

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass
class Event:
    id: str
    stream: str
    payload: dict[str, Any]


class EventBus(Protocol):
    async def publish(self, stream: str, payload: dict[str, Any]) -> str: ...

    def consume(self, stream: str) -> AsyncIterator[Event]: ...

    async def ack(self, event: Event) -> None: ...

    async def close(self) -> None: ...


class InMemoryEventBus:
    """Single-process bus for development and tests. Not durable."""

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[Event]] = defaultdict(asyncio.Queue)
        self._seq = 0

    async def publish(self, stream: str, payload: dict[str, Any]) -> str:
        self._seq += 1
        event = Event(id=str(self._seq), stream=stream, payload=payload)
        await self._queues[stream].put(event)
        return event.id

    async def consume(self, stream: str) -> AsyncIterator[Event]:
        queue = self._queues[stream]
        while True:
            yield await queue.get()

    async def ack(self, event: Event) -> None:
        self._queues[event.stream].task_done()

    async def join(self, stream: str) -> None:
        await self._queues[stream].join()

    async def close(self) -> None:
        pass


class RedisStreamEventBus:
    """Durable at-least-once delivery via Redis Streams consumer groups."""

    def __init__(self, url: str, group: str, consumer: str, block_ms: int = 5000):
        from redis.asyncio import Redis

        self._redis = Redis.from_url(url, decode_responses=True)
        self._group = group
        self._consumer = consumer
        self._block_ms = block_ms
        self._groups_ready: set[str] = set()

    async def _ensure_group(self, stream: str) -> None:
        if stream in self._groups_ready:
            return
        from redis.exceptions import ResponseError

        try:
            await self._redis.xgroup_create(stream, self._group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._groups_ready.add(stream)

    async def publish(self, stream: str, payload: dict[str, Any]) -> str:
        return await self._redis.xadd(stream, {"payload": json.dumps(payload)}, maxlen=1_000_000, approximate=True)

    async def consume(self, stream: str) -> AsyncIterator[Event]:
        await self._ensure_group(stream)
        # Re-process our own un-acked messages first (crash recovery), then new ones.
        last_id = "0"
        while True:
            response = await self._redis.xreadgroup(
                self._group, self._consumer, {stream: last_id}, count=50, block=self._block_ms
            )
            entries = response[0][1] if response else []
            if last_id == "0" and not entries:
                last_id = ">"
                continue
            for message_id, fields in entries:
                yield Event(id=message_id, stream=stream, payload=json.loads(fields["payload"]))

    async def ack(self, event: Event) -> None:
        await self._redis.xack(event.stream, self._group, event.id)

    async def close(self) -> None:
        await self._redis.aclose()
