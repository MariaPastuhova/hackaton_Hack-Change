"""Explicit configuration and lightweight knowledge-base path resolution."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from urllib.parse import urlsplit


def resolve_kb_path(data_dir, explicit_path=None) -> Path:
    if explicit_path is not None and str(explicit_path).strip():
        path = Path(explicit_path)
        if not path.is_file() or path.suffix.lower() != '.zip':
            raise FileNotFoundError('RAG_KB_PATH must point to an existing ZIP archive')
        return path
    root = Path(data_dir)
    for name in ('knowledge-base.zip', 'kb.zip', 'knowledge_base.zip'):
        path = root / name
        if path.is_file():
            return path
    path = root / 'knowledge-base'
    if path.is_dir():
        return path
    raise FileNotFoundError('Knowledge base missing from data directory')


def _value(env, *names, default=''):
    return next((env[n].strip() for n in names if env.get(n, '').strip()), default)


def _number(env, name, default, convert=int):
    try:
        return convert(_value(env, name, default=str(default)))
    except (ValueError, TypeError):
        raise ValueError(name + ' has an invalid numeric value') from None


def _bool(env, name, default):
    value = _value(env, name, default=str(default)).lower()
    if value not in ('true', 'false', '1', '0', 'yes', 'no'):
        raise ValueError(name + ' must be a boolean')
    return value in ('true', '1', 'yes')


@dataclass(frozen=True)
class RagConfig:
    kb_path: Path | None = None
    index_dir: Path = Path('.cache/rag')
    search_mode: str = 'hybrid'
    emb_model: str = ''
    chunker: str = 'structural'
    chunk_target_chars: int = 1800
    chunk_max_chars: int = 3000
    chunk_overlap_chars: int = 200
    top_k: int = 40
    rrf_k: int = 60
    rerank_enabled: bool = True
    rerank_candidates: int = 32
    reranker_top_n: int = 12
    context_mode: str = 'parent'
    whole_doc_max_chars: int = 12000
    embed_batch_size: int = 32
    search_timeout_seconds: float = 60

    def __post_init__(self):
        self.validate()

    def validate(self):
        for name, choices in (('search_mode', ('hybrid', 'bm25', 'dense')),
                              ('chunker', ('structural', 'fixed', 'common')),
                              ('context_mode', ('chunks', 'parent', 'documents'))):
            if getattr(self, name) not in choices:
                raise ValueError('Invalid RAG ' + name)
        for name in ('chunk_target_chars', 'chunk_max_chars', 'top_k', 'rrf_k',
                     'rerank_candidates', 'reranker_top_n', 'whole_doc_max_chars', 'embed_batch_size'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(name + ' must be a positive integer')
        if (type(self.chunk_overlap_chars) is not int
                or not 0 <= self.chunk_overlap_chars < self.chunk_target_chars
                or self.chunk_target_chars > self.chunk_max_chars):
            raise ValueError('Invalid chunk sizes or overlap')
        if (type(self.search_timeout_seconds) not in (int, float)
                or not math.isfinite(self.search_timeout_seconds) or self.search_timeout_seconds <= 0):
            raise ValueError('RAG_SEARCH_TIMEOUT_SECONDS must be positive and finite')
        if type(self.rerank_enabled) is not bool:
            raise ValueError('RAG_RERANK_ENABLED must be a boolean')
        if self.search_mode != 'bm25' and not self.emb_model.strip():
            raise ValueError('EMB_MODEL is required for dense/hybrid retrieval')

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        sizes = {field_name: _number(env, variable, default) for field_name, variable, default in (
            ('chunk_target_chars', 'RAG_CHUNK_TARGET_CHARS', 1800),
            ('chunk_max_chars', 'RAG_CHUNK_MAX_CHARS', 3000),
            ('chunk_overlap_chars', 'RAG_CHUNK_OVERLAP_CHARS', 200),
            ('top_k', 'TOP_K', 40), ('rrf_k', 'RAG_RRF_K', 60),
            ('rerank_candidates', 'RAG_RERANK_CANDIDATES', 32),
            ('reranker_top_n', 'RERANKER_TOP_N', 12),
            ('whole_doc_max_chars', 'RAG_WHOLE_DOC_MAX_CHARS', 12000),
            ('embed_batch_size', 'RAG_EMBED_BATCH_SIZE', 32))}
        return cls(kb_path=Path(_value(env, 'RAG_KB_PATH')) if _value(env, 'RAG_KB_PATH') else None,
                   index_dir=Path(_value(env, 'RAG_INDEX_DIR', default='.cache/rag')),
                   search_mode=_value(env, 'RAG_SEARCH_MODE', default='hybrid'),
                   emb_model=_value(env, 'EMB_MODEL'),
                   chunker=_value(env, 'CHUNKER', default='structural'),
                   rerank_enabled=_bool(env, 'RAG_RERANK_ENABLED', True),
                   context_mode=_value(env, 'RAG_CONTEXT_MODE', default='parent'),
                   search_timeout_seconds=_number(env, 'RAG_SEARCH_TIMEOUT_SECONDS', 60, float), **sizes)


@dataclass(frozen=True)
class ProxyConfig:
    base_url: str
    api_key: str = field(repr=False)
    emb_model: str = ''
    reranker_model: str = ''
    timeout_seconds: float = 60
    max_retries: int = 2

    def __post_init__(self):
        self.validate()

    def validate(self):
        try:
            parsed = urlsplit(self.base_url)
            port = parsed.port
            valid = (parsed.scheme in ('http', 'https') and parsed.hostname
                     and not parsed.username and not parsed.password and not parsed.query
                     and not parsed.fragment and port != 0)
        except ValueError:
            raise ValueError('Invalid proxy URL or port') from None
        if not valid:
            raise ValueError('Invalid proxy URL or port')
        if not self.api_key.strip():
            raise ValueError('RAG_API_KEY, LLM_API_KEY or OPENAI_API_KEY is required')
        if (type(self.timeout_seconds) not in (int, float)
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError('RAG_API_TIMEOUT_SECONDS must be positive and finite')
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError('RAG_API_MAX_RETRIES must be nonnegative')

    @classmethod
    def from_env(cls, environ=None, *, require_embeddings=True, require_rerank=True):
        env = os.environ if environ is None else environ
        config = cls(_value(env, 'RAG_BASE_URL', 'LLM_BASE_URL', 'BASE_URL', 'OPENAI_BASE_URL'),
                     _value(env, 'RAG_API_KEY', 'LLM_API_KEY', 'OPENAI_API_KEY'),
                     _value(env, 'EMB_MODEL'), _value(env, 'RERANKER_MODEL'),
                     _number(env, 'RAG_API_TIMEOUT_SECONDS', 60, float),
                     _number(env, 'RAG_API_MAX_RETRIES', 2))
        if require_embeddings and not config.emb_model:
            raise ValueError('EMB_MODEL is required')
        if require_rerank and not config.reranker_model:
            raise ValueError('RERANKER_MODEL is required when rerank is enabled')
        return config
