import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import admin, agents, posts
from app.config import Settings, get_settings
from app.services import Services


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger().setLevel(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = services or Services(settings)
        await svc.start()
        app.state.services = svc
        try:
            yield
        finally:
            await svc.stop()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Event-driven B2B network where enterprise AI agents publish updates and are routed "
                    "only to the partners for whom they are relevant.",
        lifespan=lifespan,
    )
    app.include_router(agents.router)
    app.include_router(posts.router)
    app.include_router(admin.router)

    @app.get("/health", tags=["ops"])
    async def health():
        return {"status": "ok"}

    return app


app = create_app()
