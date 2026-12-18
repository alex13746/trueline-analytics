from pathlib import Path
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from config import settings
from db.models import Base


def _prepare_sqlite_dir(url: str) -> None:
    if url.startswith("sqlite"):
        Path("data").mkdir(parents=True, exist_ok=True)


_prepare_sqlite_dir(settings.database_url)

engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


def _run_schema_migrations(sync_conn) -> None:
    """Безопасная идемпотентная миграция существующих таблиц SQLite/PostgreSQL при обновлении до v3.0."""
    insp = inspect(sync_conn)
    for table_name in ("matches", "shadow_predictions"):
        if not insp.has_table(table_name):
            continue
        cols = {c["name"] for c in insp.get_columns(table_name)}
        if "provider" not in cols:
            sync_conn.execute(
                text(f"ALTER TABLE {table_name} ADD COLUMN provider VARCHAR(24) DEFAULT 'sstats'")
            )


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_run_schema_migrations)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
