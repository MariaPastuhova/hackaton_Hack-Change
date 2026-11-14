from __future__ import annotations
from fastapi import APIRouter


router = APIRouter(prefix="/system", tags=["system"])


@router.get("/health")
async def health():
    """
    liveness-probe
    """
    return {"status": "ok"}


@router.get("/ready")
async def ready() -> dict[str, bool]:
    """
    readiness-probe
    """
    return {"ready": True}
