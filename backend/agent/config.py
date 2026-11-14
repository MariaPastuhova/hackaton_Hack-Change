"""Explicit agent settings. Environment is read only when constructing a config."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class AgentConfig:
    retrieval_top_k: int = 8

    def __post_init__(self):
        if type(self.retrieval_top_k) is not int or not 1 <= self.retrieval_top_k <= 30:
            raise ValueError('AGENT_RETRIEVAL_TOP_K must be between 1 and 30')

    @classmethod
    def from_env(cls):
        value = os.getenv('AGENT_RETRIEVAL_TOP_K', '').strip()
        try:
            return cls(retrieval_top_k=int(value) if value else 8)
        except ValueError:
            raise ValueError('AGENT_RETRIEVAL_TOP_K must be an integer between 1 and 30') from None
