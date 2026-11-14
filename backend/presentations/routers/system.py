from __future__ import annotations
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse


router = APIRouter(prefix="/system", tags=["system"])


@router.get("/health")
async def health():
    """
    liveness-probe
    """
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request):
    """
    readiness-probe
    """
    ready = not getattr(request.app.state, 'rag_required', False) or getattr(request.app.state, 'rag_ready', False)
    return JSONResponse({'ready': ready}, status_code=200 if ready else 503)
