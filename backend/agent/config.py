"""Explicit agent settings. Environment is read only when constructing a config."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class AgentConfig:
    retrieval_top_k: int = 8
    llm_context_window: int = 1_000_000
    rag_context_tokens: int = 64_000
    citation_anchors: bool = True

    def __post_init__(self):
        if type(self.citation_anchors) is not bool:
            raise ValueError('AGENT_CITATION_ANCHORS must be a boolean')
        if type(self.retrieval_top_k) is not int or not 1 <= self.retrieval_top_k <= 30:
            raise ValueError('AGENT_RETRIEVAL_TOP_K must be between 1 and 30')
        for name in ('llm_context_window', 'rag_context_tokens'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name.upper() + ' must be a positive integer')

    @classmethod
    def from_env(cls):
        values = {}
        for field, variable, default in (
                ('retrieval_top_k', 'AGENT_RETRIEVAL_TOP_K', 8),
                ('llm_context_window', 'LLM_CONTEXT_WINDOW', 1_000_000),
                ('rag_context_tokens', 'RAG_CONTEXT_TOKENS', 64_000)):
            value = os.getenv(variable, '').strip()
            try:
                values[field] = int(value) if value else default
            except ValueError:
                raise ValueError(variable + ' must be an integer') from None
        anchors = os.getenv('AGENT_CITATION_ANCHORS', 'true').strip().lower() or 'true'
        if anchors not in ('true', 'false'):
            raise ValueError('AGENT_CITATION_ANCHORS must be true or false')
        return cls(**values, citation_anchors=anchors == 'true')
