from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from presentations.routers.system import router as system_router
from presentations.routers.chat import router as chat_router
from presentations.routers.documents import router as documents_router


@asynccontextmanager
async def rag_lifespan(app):
    """Prepare the shared index before readiness; close after requests finish."""
    app.state.rag_required = True
    app.state.rag_ready = False

    def initialize():
        from agent.factory import create_agent
        from rag.factory import create_retriever
        retriever = create_retriever(data_dir=Path(os.getenv('DATA_DIR', 'data')),
                                     deadline=time.monotonic() + 1050)
        try:
            return retriever, create_agent(retriever=retriever)
        except BaseException:
            retriever.close()
            raise

    retriever, agent = await run_in_threadpool(initialize)
    app.state.rag, app.state.agent = retriever, agent
    app.state.rag_ready = True
    try:
        yield
    finally:
        app.state.rag_ready = False
        app.state.agent = None
        app.state.rag = None
        await run_in_threadpool(retriever.close)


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
    app.include_router(documents_router)

    return app
