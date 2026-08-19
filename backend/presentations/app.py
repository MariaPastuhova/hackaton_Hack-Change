from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from settings.settings import settings
from infrastructure.postgres.connection import init_db, dispose_db
from presentations.routers.system import router as system_router


def create_app() -> FastAPI:
    app = FastAPI(
        root_path="/api"
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)

    @app.on_event("startup")
    async def _startup():
        await init_db()

    @app.on_event("shutdown")
    async def _shutdown():
        await dispose_db()

    return app
