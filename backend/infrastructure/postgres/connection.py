from __future__ import annotations

from collections.abc import AsyncGenerator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)

from settings.settings import settings

engine: AsyncEngine = create_async_engine(
    settings.database_url,
    echo=settings.DB_ECHO,
    pool_pre_ping=True,
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
)

AsyncSessionFactory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


# Dependency
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionFactory() as session:
        yield session


def get_engine() -> AsyncEngine:
    """Вернуть общий engine"""
    return engine


async def init_db() -> None:
    """Проверить доступность БД на старте приложения"""
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))


async def dispose_db() -> None:
    """Корректно закрыть пул соединений при остановке приложения"""
    await engine.dispose()
