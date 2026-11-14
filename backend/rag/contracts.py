"""Internal immutable records; public contracts come from legal_types only."""
from dataclasses import dataclass
import time
from typing import Protocol, Sequence

from legal_types import DateCondition, Fragment, Retriever, RetrievalLimitError, SearchFilters


def check_deadline(deadline: float | None) -> float:
    remaining = float('inf') if deadline is None else deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('RAG time budget exhausted')
    return remaining


@dataclass(frozen=True)
class SourceRange:
    document_id: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class StructuralNode:
    node_id: str
    document_id: str
    parent_id: str | None
    locator: str | None
    start_char: int
    end_char: int
    kind: str = 'clause'


@dataclass(frozen=True)
class Document:
    document_id: str
    source_filename: str
    raw_text: str
    title: str
    content_hash: str = ''
    kind: str = 'unknown'
    family_id: str | None = None
    contract_id: str | None = None
    counterparty: str | None = None
    counterparty_id: str | None = None
    revision: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    signed_date: str | None = None
    exported_date: str | None = None
    amends_document_id: str | None = None
    amended_clauses: tuple[str, ...] = ()
    date_conditions: tuple[DateCondition, ...] = ()
    metadata_evidence: tuple[tuple[str, SourceRange], ...] = ()
    external_links: tuple[str, ...] = ()
    suspicious_ranges: tuple[SourceRange, ...] = ()


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    document_id: str
    parent_id: str
    start_char: int
    end_char: int
    embedding_text: str
    lexical_tokens: tuple[str, ...]


@dataclass(frozen=True)
class Relation:
    source_id: str
    target_id: str
    kind: str
    affected_clauses: tuple[str, ...] = ()
    conditions: tuple[DateCondition, ...] = ()
    evidence: tuple[SourceRange, ...] = ()


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float
    ranks: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class EvidenceGroup:
    ranges: tuple[SourceRange, ...]
    anchor_id: str


class ModelClient(Protocol):
    def embed(self, texts: Sequence[str], deadline: float | None): ...
    def rerank(self, query: str, candidates: Sequence[str], top_n: int,
               deadline: float | None) -> list[int]: ...


class ModelUnavailableError(RuntimeError):
    """A temporary model failure for which a lexical fallback is permitted."""
