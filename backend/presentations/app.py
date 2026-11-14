from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from presentations.routers.system import router as system_router
from presentations.routers.chat import router as chat_router


def create_app(*, agent=None, lifespan=None) -> FastAPI:
    app = FastAPI(
        root_path="/api", lifespan=lifespan,
    )
    if agent is not None:
        app.state.agent = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(chat_router)

    return app
