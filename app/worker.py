"""Standalone routing worker: `python -m app.worker`.

Run one or more of these against Redis Streams (set REDIS_URL and a unique
CONSUMER_NAME per replica) with RUN_WORKER_IN_PROCESS=false on the API pods.
"""

import asyncio
import logging
import signal

from app.config import get_settings
from app.services import Services


async def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not settings.redis_url:
        raise SystemExit("REDIS_URL is required for an out-of-process worker")

    services = Services(settings)
    await services.start(run_workers=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows
            pass
    try:
        await stop.wait()
    finally:
        await services.stop()


if __name__ == "__main__":
    asyncio.run(main())
