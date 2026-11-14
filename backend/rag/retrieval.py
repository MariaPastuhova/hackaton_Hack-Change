"""Independent BM25/dense branches and deterministic reciprocal-rank fusion."""
from collections import defaultdict
import logging
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .contracts import ModelUnavailableError, SearchHit, check_deadline
from .index import normalize_vectors
from .ingestion import normalize, tokenize

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(rankings, k=60):
    scores, ranks = defaultdict(float), defaultdict(list)
    for branch, ranking in rankings.items():
        for rank, chunk_id in enumerate(dict.fromkeys(ranking), 1):
            scores[chunk_id] += 1 / (k + rank)
            ranks[chunk_id].append((branch, rank))
    return [SearchHit(cid, scores[cid], tuple(ranks[cid]))
            for cid in sorted(scores, key=lambda c: (-scores[c], c))]


def _entity(text):
    return re.sub(r'[«»"\s]', '', normalize(text or '')).removeprefix('ооо')


def filter_priority(document, filters):
    """Soft ordering only: unknown metadata and legal sources remain candidates."""
    priority = 0
    if filters.contract_id and document.contract_id:
        priority += 4 if normalize(filters.contract_id) == normalize(document.contract_id) else -4
    if filters.counterparty and document.counterparty:
        priority += 3 if _entity(filters.counterparty) == _entity(document.counterparty) else -3
    # An unspecified event never becomes today's date. Unknown intervals give no preference.
    event_dates = []
    if filters.event_date:
        event_dates.append(filters.event_date)
    event_dates.extend(d.value for d in filters.dates if d.kind == (filters.validity_event or 'legal_as_of'))
    periods = [p for p in filters.periods if p.kind == (filters.validity_event or 'legal_as_of')]
    intervals = [(value, value) for value in event_dates] + [(p.start, p.end) for p in periods]
    for start, end in intervals:
        if document.valid_from and end < document.valid_from or document.valid_to and start > document.valid_to:
            priority -= 1
        elif document.valid_from and document.valid_to and document.valid_from <= start <= end <= document.valid_to:
            priority += 1
    return priority


class HybridRetriever:
    def __init__(self, index, config, models=None):
        self.index, self.config, self.models = index, config, models
        self.byid = {c.chunk_id: c for c in index.chunks}
        self._bm25 = BM25Okapi([c.lexical_tokens for c in index.chunks], k1=1.5, b=0.75)
        inverted = defaultdict(set)
        for i, chunk in enumerate(index.chunks):
            for token in set(chunk.lexical_tokens):
                inverted[token].add(i)
        self._inverted = dict(inverted)

    def search(self, query, filters, top_k, deadline):
        check_deadline(deadline)
        rankings = {}
        if self.config.search_mode in ('bm25', 'hybrid'):
            tokens = tokenize(query)
            matched = set().union(*(self._inverted.get(t, set()) for t in tokens))
            if matched:
                scores = self._bm25.get_scores(tokens)
                # Even a negative BM25 score can be a valid term match in a tiny corpus.
                order = sorted(matched, key=lambda i: (-float(scores[i]), self.index.chunks[i].chunk_id))
                rankings['bm25'] = [self.index.chunks[i].chunk_id for i in order[:self.config.top_k]]
            else:
                rankings['bm25'] = []
        check_deadline(deadline)
        if self.config.search_mode in ('dense', 'hybrid'):
            if self.index.embeddings is None:
                if self.config.search_mode == 'dense':
                    raise RuntimeError('Dense index is unavailable')
                logger.info('rag_search dense_unavailable fallback=bm25')
            else:
                try:
                    vector = normalize_vectors(self.models.embed([query], deadline), 1)[0]
                    check_deadline(deadline)
                    if vector.shape[0] != self.index.embeddings.shape[1]:
                        raise RuntimeError('Query embedding dimension differs from index')
                    scores = self.index.embeddings @ vector
                    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.index.chunks[i].chunk_id))
                    rankings['dense'] = [self.index.chunks[i].chunk_id for i in order[:self.config.top_k]]
                except ModelUnavailableError:
                    check_deadline(deadline)
                    if self.config.search_mode == 'dense':
                        raise RuntimeError('Dense search is unavailable') from None
                    logger.warning('rag_search dense_failure fallback=bm25')
        check_deadline(deadline)
        hits = reciprocal_rank_fusion(rankings, self.config.rrf_k)
        # Apply entity/time hints after independent candidate generation; never hard-filter.
        hits.sort(key=lambda hit: (-filter_priority(self.index.documents[self.byid[hit.chunk_id].document_id], filters),
                                   -hit.score, hit.chunk_id))
        inputs = min(len(hits), max(self.config.rerank_candidates, self.config.reranker_top_n, top_k))
        outputs = min(inputs, max(self.config.reranker_top_n, top_k))
        candidates = hits[:inputs]
        if self.config.rerank_enabled and candidates:
            try:
                check_deadline(deadline)
                order = self.models.rerank(query, [self.byid[h.chunk_id].embedding_text for h in candidates], outputs, deadline)
                if (len(order) != outputs or any(type(i) is not int or not 0 <= i < inputs for i in order)
                        or len(set(order)) != len(order)):
                    raise RuntimeError('Invalid reranker order')
                hits = [SearchHit(candidates[i].chunk_id, candidates[i].score,
                                  candidates[i].ranks + (('rerank', rank),)) for rank, i in enumerate(order, 1)]
            except TimeoutError:
                raise
            except Exception as exc:
                check_deadline(deadline)
                logger.warning('rag_search rerank_failure fallback=rrf error=%s', type(exc).__name__)
                hits = hits[:outputs]
        else:
            hits = hits[:outputs]
        check_deadline(deadline)
        logger.debug('rag_candidates index=%s branches=%s ranks=%s', self.index.manifest['index_key'],
                     list(rankings), [(h.chunk_id, h.ranks) for h in hits])
        return hits
