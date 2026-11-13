"""Agent construction with an injected retrieval implementation."""
import os
from legal_agent import LegalAgent
from llm_client import ModelConfig, ProxyLLM
from rag_mock import MockRAG


def create_agent(*, retriever=None, allow_mock=False):
    if retriever is None:
        if not allow_mock:
            raise RuntimeError('Real RAG not connected. Supply retriever explicitly; mocks are local-only.')
        retriever = MockRAG(os.getenv('MOCK_RAG_SCENARIO', 'found'))
    return LegalAgent(retriever, ProxyLLM(ModelConfig.from_env()), int(os.getenv('TOP_K', '8')))
