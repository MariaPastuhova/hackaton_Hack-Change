"""Agent construction with an injected retrieval implementation."""
import os
import importlib
import sys
from pathlib import Path
import time
from .service import LegalAgent
from .llm_client import ModelConfig, ProxyLLM


def create_agent(*, retriever=None, allow_mock=False):
    if retriever is None:
        if not allow_mock:
            raise RuntimeError('Real RAG not connected. Supply retriever explicitly; mocks are local-only.')
        from .mock import MockRAG
        retriever = MockRAG(os.getenv('MOCK_RAG_SCENARIO', 'found'))
    return LegalAgent(retriever, ProxyLLM(ModelConfig.from_env()), int(os.getenv('TOP_K', '8')))


def retriever_factory():
    """Load the production factory; the module must be shipped in the ZIP root."""
    target = os.getenv('RETRIEVER_FACTORY', 'rag_retriever:create_retriever').strip()
    module_name, separator, name = target.partition(':')
    if not separator or not module_name.isidentifier() or not name.isidentifier():
        raise ValueError('RETRIEVER_FACTORY must be module:function with a root-level module')
    factory = getattr(importlib.import_module(module_name), name)
    if not callable(factory):
        raise TypeError('Retriever factory must be callable')
    return factory


def create_server_agent(data_dir, deadline):
    """Initialize the model and index once within the shared process budget."""
    deadline = deadline if deadline is not None else time.monotonic() + 1050
    model = ProxyLLM(ModelConfig.from_env())
    top_k = int(os.getenv('TOP_K', '8'))
    if not 1 <= top_k <= 30:
        raise ValueError('TOP_K must be between 1 and 30')
    factory = retriever_factory()
    if time.monotonic() >= deadline:
        raise TimeoutError('Startup time budget exhausted')
    retriever = factory(data_dir=Path(data_dir), deadline=deadline)
    # Do not import local synthetic data in the production path.
    mock_module = sys.modules.get(__package__ + '.mock')
    mock_type = getattr(mock_module, 'MockRAG', ())
    if not callable(getattr(retriever, 'search', None)) or isinstance(retriever, mock_type):
        raise TypeError('Production factory must return a real Retriever')
    if time.monotonic() >= deadline:
        raise TimeoutError('Startup time budget exhausted')
    return LegalAgent(retriever, model, top_k)
