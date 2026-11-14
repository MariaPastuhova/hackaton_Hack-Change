"""Ready application dependencies; resource construction belongs to lifespan."""
from fastapi import HTTPException, Request

from agent import LegalAgent


def get_agent(request: Request) -> LegalAgent:
    agent = getattr(request.app.state, 'agent', None)
    if agent is None:
        raise HTTPException(status_code=503, detail='Legal agent is not configured')
    return agent
