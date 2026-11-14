"""FastAPI adapter for the shared legal-agent pipeline."""
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from legal_types import Message
from agent import LegalAgent
from presentations.dependencies import get_agent


class ChatMessage(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=60000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=60000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=100)


router = APIRouter(tags=['chat'])


@router.post('/chat')
async def chat(request: ChatRequest, agent: LegalAgent = Depends(get_agent)):
    try:
        result = await run_in_threadpool(agent.answer, request.question,
            [Message(m.role, m.content) for m in request.history])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return result.to_dict()
