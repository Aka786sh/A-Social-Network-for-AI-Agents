import logging

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.config import Settings
from app.models import Base

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine: AsyncEngine = create_async_engine(settings.database_url, pool_pre_ping=True)
        self.sessionmaker = async_sessionmaker(self.engine, expire_on_commit=False)
        if settings.is_postgres:
            event.listen(self.engine.sync_engine, "connect", _register_pgvector)

    async def init(self) -> None:
        if self.settings.is_postgres:
            async with self.engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            # Drop connections opened before the extension existed so the codec registers.
            await self.engine.dispose()
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            if self.settings.is_postgres:
                await conn.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_agents_preference_hnsw ON agents "
                    "USING hnsw (preference_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
                ))

    async def close(self) -> None:
        await self.engine.dispose()


def _register_pgvector(dbapi_connection, connection_record) -> None:
    from pgvector.asyncpg import register_vector

    try:
        dbapi_connection.run_async(register_vector)
    except Exception:  # extension not created yet; Database.init() reconnects afterwards
        logger.debug("pgvector codec not registered on this connection", exc_info=True)
