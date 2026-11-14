"""Reusable synchronous proxy client with bounded retries and validated responses."""
import logging
import math
import time

import httpx

from .contracts import ModelUnavailableError, check_deadline
from .index import normalize_vectors

logger = logging.getLogger(__name__)


class ProxyClient:
    def __init__(self, config, *, client=None, limiter=None):
        config.validate()
        self.config = config
        self._client = client if client is not None else httpx.Client()
        self._owns_client = client is None
        self._limiter = limiter
        self._closed = False

    def _request(self, endpoint, payload, deadline):
        if self._closed:
            raise RuntimeError('RAG model client is closed')
        for attempt in range(self.config.max_retries + 1):
            remaining = check_deadline(deadline)
            acquired = False
            try:
                if self._limiter is not None:
                    acquired = self._limiter.acquire(timeout=min(remaining, self.config.timeout_seconds))
                    if not acquired:
                        check_deadline(deadline)
                        raise ModelUnavailableError('Model concurrency limit unavailable')
                timeout = min(check_deadline(deadline), self.config.timeout_seconds)
                response = self._client.post(self.config.base_url.rstrip('/') + '/' + endpoint,
                    headers={'Authorization': 'Bearer ' + self.config.api_key}, json=payload,
                    timeout=httpx.Timeout(timeout))
                check_deadline(deadline)
                if response.status_code == 429 or response.status_code >= 500:
                    raise ModelUnavailableError('Model proxy temporarily unavailable')
                if not 200 <= response.status_code < 300:
                    raise RuntimeError('Model proxy rejected request')
                try:
                    result = response.json()
                except ValueError as exc:
                    raise RuntimeError('Model proxy returned invalid JSON') from exc
                check_deadline(deadline)
                return result
            except (httpx.TimeoutException, httpx.TransportError, ModelUnavailableError) as exc:
                check_deadline(deadline)
                if attempt == self.config.max_retries:
                    raise ModelUnavailableError('Model proxy temporarily unavailable') from exc
                logger.info('rag_api retry endpoint=%s attempt=%d error=%s', endpoint, attempt + 1, type(exc).__name__)
            finally:
                if acquired:
                    self._limiter.release()
            delay = min(0.25 * (2 ** attempt), check_deadline(deadline))
            time.sleep(delay)
            check_deadline(deadline)
        raise RuntimeError('Model request failed')

    def embed(self, texts, deadline=None):
        check_deadline(deadline)
        if not self.config.emb_model or not texts or any(not isinstance(t, str) or not t for t in texts):
            raise ValueError('Embedding model and nonempty input texts are required')
        data = self._request('embeddings', {'model': self.config.emb_model,
            'input': list(texts), 'encoding_format': 'float'}, deadline)
        try:
            records = data['data']
            if not isinstance(records, list) or len(records) != len(texts):
                raise ValueError('count')
            vectors = [None] * len(texts)
            for record in records:
                index = record['index']
                vector = record['embedding']
                if (type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None
                        or not isinstance(vector, list) or not vector
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)):
                    raise ValueError('record')
                vectors[index] = vector
            result = normalize_vectors(vectors, len(texts))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError('Invalid embeddings response') from exc
        check_deadline(deadline)
        return result

    def rerank(self, query, candidates, top_n, deadline=None):
        check_deadline(deadline)
        if not self.config.reranker_model:
            raise ValueError('RERANKER_MODEL is required')
        data = self._request('rerank', {'model': self.config.reranker_model,
            'query': query, 'documents': list(candidates), 'top_n': top_n}, deadline)
        try:
            results = data.get('results', data.get('data'))
            if not isinstance(results, list) or len(results) != min(top_n, len(candidates)):
                raise ValueError('count')
            order = []
            for result in results:
                index = result['index']
                score = result.get('relevance_score', result.get('score'))
                if (type(index) is not int or not 0 <= index < len(candidates) or index in order
                        or score is not None and (type(score) not in (int, float) or not math.isfinite(score))):
                    raise ValueError('index or score')
                order.append(index)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError('Invalid reranker response') from exc
        check_deadline(deadline)
        return order

    def close(self):
        if not self._closed:
            self._closed = True
            if self._owns_client:
                self._client.close()
