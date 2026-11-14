import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from rag.clients import ProxyClient
from rag.config import ProxyConfig
from rag.contracts import ModelUnavailableError


class RagClientTests(unittest.TestCase):
    def client(self, handler, **kwargs):
        http = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(http.close)
        return ProxyClient(ProxyConfig('https://proxy/custom', 'secret-key', 'emb-name', 'rank-name', **kwargs), client=http)

    def test_embedding_indices_normalization_and_rerank_formats(self):
        requests = []
        def handler(request):
            body = json.loads(request.content)
            requests.append((request.url.path, body, request.headers['Authorization']))
            if request.url.path.endswith('embeddings'):
                return httpx.Response(200, json={'data': [{'index': 1, 'embedding': [0, 2]}, {'index': 0, 'embedding': [3, 0]}]})
            return httpx.Response(200, json={'data': [{'index': 1, 'score': .8}, {'index': 0, 'score': .4}]})
        client = self.client(handler)
        vectors = client.embed(['a', 'b'], time.monotonic() + 2)
        self.assertTrue(np.array_equal(vectors, np.eye(2, dtype=np.float32)))
        self.assertEqual(client.rerank('q', ['first', 'second'], 2, time.monotonic() + 2), [1, 0])
        self.assertEqual(requests[0][0], '/custom/embeddings')
        self.assertEqual(requests[0][1]['model'], 'emb-name')
        self.assertEqual(requests[1][1]['model'], 'rank-name')
        self.assertEqual(requests[0][2], 'Bearer secret-key')

    def test_invalid_model_responses_are_never_empty_success(self):
        for data in ({'data': []}, {'data': [{'index': 0, 'embedding': [0, 0]}]},
                     {'data': [{'index': True, 'embedding': [1, 0]}]},
                     {'data': [{'index': 0, 'embedding': [float('inf'), 1]}]},
                     {'data': [{'index': 0, 'embedding': ['1', 1]}]}):
            with self.subTest(data=data):
                client = self.client(lambda r: httpx.Response(200, content=json.dumps(data).encode()))
                with self.assertRaises(RuntimeError):
                    client.embed(['one'], time.monotonic() + 2)
        for results in ([], [{'index': 0}, {'index': 0}], [{'index': 2}, {'index': 0}]):
            with self.subTest(results=results):
                client = self.client(lambda r: httpx.Response(200, json={'results': results}))
                with self.assertRaises(RuntimeError):
                    client.rerank('q', ['a', 'b'], 2, time.monotonic() + 2)

    def test_only_temporary_errors_retry_and_deadline_stops_new_requests(self):
        for status, count, error in ((401, 1, RuntimeError), (403, 1, RuntimeError),
                                     (400, 1, RuntimeError), (429, 3, ModelUnavailableError),
                                     (503, 3, ModelUnavailableError)):
            calls = []
            def handler(request):
                calls.append(request)
                return httpx.Response(status)
            client = self.client(handler, max_retries=2)
            with self.subTest(status=status), patch('rag.clients.time.sleep'), self.assertRaises(error):
                client.embed(['text'], time.monotonic() + 3)
            self.assertEqual(len(calls), count)
        calls = []
        def delayed(request):
            calls.append(request)
            time.sleep(.03)
            return httpx.Response(503)
        client = self.client(delayed, max_retries=2)
        with self.assertRaises(TimeoutError):
            client.embed(['text'], time.monotonic() + .01)
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(calls[0].extensions['timeout']['read'], .01)
        with self.assertRaises(TimeoutError):
            client.embed(['text'], time.monotonic() - 1)
        self.assertEqual(len(calls), 1)

    def test_limiter_wait_consumes_the_deadline(self):
        calls = []
        client = self.client(lambda r: calls.append(r))
        client._limiter = threading.BoundedSemaphore(1)
        client._limiter.acquire()
        with self.assertRaises(TimeoutError):
            client.embed(['text'], time.monotonic() + .01)
        self.assertFalse(calls)

    def test_expiry_after_successful_response_still_raises_timeout(self):
        def delayed(request):
            time.sleep(.03)
            return httpx.Response(200, json={'data': [{'index': 0, 'embedding': [1, 0]}]})
        client = self.client(delayed)
        with self.assertRaises(TimeoutError):
            client.embed(['text'], time.monotonic() + .01)

    def test_real_delayed_http_uses_remaining_budget_and_does_not_retry(self):
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                calls.append(self.path)
                self.rfile.read(int(self.headers['Content-Length']))
                time.sleep(.1)
                try:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"data":[{"index":0,"embedding":[1,0]}]}')
                except (BrokenPipeError, ConnectionResetError):
                    pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = ProxyClient(ProxyConfig(f'http://127.0.0.1:{server.server_port}', 'key', 'emb', max_retries=2),
                             client=httpx.Client(trust_env=False))
        try:
            with self.assertRaises(TimeoutError):
                client.embed(['text'], time.monotonic() + .04)
            self.assertEqual(calls, ['/embeddings'])
        finally:
            client._client.close()
            server.shutdown()
            server.server_close()
            thread.join()
