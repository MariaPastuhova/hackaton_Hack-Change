"""Shared agent/RAG contracts. No web framework or database required."""
from dataclasses import dataclass, field, asdict
from typing import Literal, Protocol


@dataclass(frozen=True)
class EventDate:
    kind: Literal['legal_as_of', 'contract_signed', 'specification_signed', 'delivery']
    value: str
    evidence: str  # exact excerpt from a user message, not from assistant history


@dataclass(frozen=True)
class EventPeriod:
    kind: Literal['legal_as_of', 'contract_signed', 'specification_signed', 'delivery']
    start: str  # inclusive ISO date
    end: str  # inclusive ISO date; boundaries computed from stated precision
    precision: Literal['month', 'year', 'range']
    evidence: str


@dataclass(frozen=True)
class DateCondition:
    event_kind: Literal['legal_as_of', 'contract_signed', 'specification_signed', 'delivery']
    operator: Literal['gt', 'ge', 'lt', 'le', 'eq']
    value: str
    evidence: str  # exact excerpt from this fragment


@dataclass(frozen=True)
class SearchFilters:
    contract_id: str | None = None
    counterparty: str | None = None
    event_date: str | None = None  # legal_as_of only; never a delivery/signature date
    dates: tuple[EventDate, ...] = ()
    periods: tuple[EventPeriod, ...] = ()
    validity_event: str | None = None  # explicit, grounded event governing the historical question


@dataclass(frozen=True)
class Fragment:
    chunk_id: str
    document_id: str
    title: str
    text: str
    clause: str | None = None
    contract_id: str | None = None
    counterparty: str | None = None
    revision: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None  # inclusive
    amends_document_id: str | None = None
    page: int | None = None
    counterparty_id: str | None = None  # optional stable RAG identity, not guessed by LLM
    amended_clauses: tuple[str, ...] = ()
    date_conditions: tuple[DateCondition, ...] = ()


class Retriever(Protocol):
    def search(self, query: str, filters: SearchFilters, top_k: int = 8) -> list[Fragment]: ...


class LanguageModel(Protocol):
    def complete(self, stage: str, payload: dict) -> dict: ...


@dataclass(frozen=True)
class Message:
    role: Literal['user', 'assistant']
    content: str


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    quote: str


@dataclass
class AgentResult:
    status: Literal['answered', 'partial', 'needs_clarification', 'insufficient_evidence']
    answer: str
    sources: list[Fragment] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    search_count: int = 0
    verification: str = 'not_performed'

    def to_dict(self) -> dict:
        return asdict(self)
