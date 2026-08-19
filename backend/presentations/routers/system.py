from __future__ import annotations
from fastapi import APIRouter
from sqlalchemy import text
from infrastructure.postgres.connection import get_engine


router = APIRouter(prefix="/system", tags=["system"])


@router.get("/health")
async def health():
    """
    liveness-probe
    """
    return {"status": "ok"}


@router.get("/ready")
async def ready():
    """
    readiness-probe
    """
    engine = get_engine()
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return {"ready": True}
