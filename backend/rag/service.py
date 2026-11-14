"""Public synchronous service and explicit construction of a prepared snapshot."""
import logging
import math
import threading
import time
from uuid import uuid4

from legal_types import Fragment, RetrievalLimitError, SearchFilters
from .context import EvidenceExpander
from .contracts import check_deadline
from .index import load_or_build_index
from .retrieval import HybridRetriever

logger = logging.getLogger(__name__)


class RagService:
    def __init__(self, index, config, models=None):
        self.index, self.config = index, config
        self.retriever = HybridRetriever(index, config, models)
        self.expander = EvidenceExpander(index, config)
        self._owned_resources = []
        self._close_lock = threading.Lock()
        self._closed = False

    def search(self, query: str, filters: SearchFilters, top_k: int = 8) -> list[Fragment]:
        return self.search_with_deadline(query, filters, top_k,
                                         time.monotonic() + self.config.search_timeout_seconds)

    def search_with_deadline(self, query: str, filters: SearchFilters, top_k: int,
                             deadline: float) -> list[Fragment]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be a nonempty string')
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        if not isinstance(filters, SearchFilters):
            raise ValueError('filters must be SearchFilters')
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError('deadline must be a finite monotonic timestamp')
        started = time.monotonic()
        deadline = min(deadline, started + self.config.search_timeout_seconds)
        check_deadline(deadline)
        if self._closed:
            raise RuntimeError('RAG service is closed')
        request_id = uuid4().hex
        try:
            hits = self.retriever.search(query.strip(), filters, top_k, deadline)
            check_deadline(deadline)
            groups = self.expander.expand(hits, filters)
            check_deadline(deadline)
            fragments = self.expander.select_groups(groups, top_k)
            check_deadline(deadline)
            logger.info('rag_search request_id=%s index=%s mode=%s context=%s anchors=%d groups=%d fragments=%d elapsed=%.4f',
                        request_id, self.index.manifest['index_key'], self.config.search_mode,
                        self.config.context_mode, len(hits), len(groups), len(fragments), time.monotonic() - started)
            logger.debug('rag_ranges request_id=%s ranges=%s', request_id,
                         [(f.document_id, f.start_char, f.end_char) for f in fragments])
            return fragments
        except (TimeoutError, RetrievalLimitError):
            raise
        except Exception as exc:
            check_deadline(deadline)
            raise RuntimeError('RAG search failed') from exc

    def close(self):
        """Idempotently close only resources adopted by the application factory."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            for resource in self._owned_resources:
                resource.close()


def create_rag(config, models=None, deadline=None):
    config.validate()
    check_deadline(deadline)
    if config.kb_path is None:
        raise ValueError('A resolved kb_path is required')
    if (config.search_mode != 'bm25' or config.rerank_enabled) and models is None:
        raise ValueError('Active model operations require a model client')
    index = load_or_build_index(config.kb_path, config, models, deadline)
    service = RagService(index, config, models)
    check_deadline(deadline)
    return service
