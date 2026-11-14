from dataclasses import asdict
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from agent.service import LegalAgent
from agent.llm_client import TASKS
from legal_types import SearchFilters
from rag.factory import create_retriever
from rag.service import create_rag
from rag_support import BASE, Models, config, corpus
from scripts.build_submission import build_submission
from submission.solution import preflight
from test_agent import ScriptedModel, candidate


class RagIntegrationTests(unittest.TestCase):
    def test_factory_offline_and_owned_client_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            env = {'RAG_SEARCH_MODE': 'bm25', 'RAG_RERANK_ENABLED': 'false', 'RAG_INDEX_DIR': str(Path(tmp) / 'index')}
            with patch.dict(os.environ, env, clear=True), patch('rag.factory.ProxyClient') as client:
                rag = create_retriever(data_dir=Path(tmp), deadline=time.monotonic() + 5)
                self.assertTrue(rag.search('адрес', SearchFilters()))
                client.assert_not_called()
                rag.close()
                rag.close()
            models = Models()
            env.update(LLM_BASE_URL='http://proxy', LLM_API_KEY='key', EMB_MODEL='emb', RAG_SEARCH_MODE='hybrid')
            with patch.dict(os.environ, env, clear=True), patch('rag.factory.ProxyClient', return_value=models):
                owned = create_retriever(data_dir=Path(tmp), deadline=time.monotonic() + 5)
                owned.close()
                owned.close()
            self.assertEqual(models.closed, 1)
            models = Models()
            with patch.dict(os.environ, env, clear=True), patch('rag.factory.ProxyClient', return_value=models), \
                    patch('rag.factory.create_rag', side_effect=RuntimeError('initialization failed')):
                with self.assertRaises(RuntimeError):
                    create_retriever(data_dir=Path(tmp), deadline=time.monotonic() + 5)
            self.assertEqual(models.closed, 1)
            borrowed = Models()
            service = create_rag(config(tmp, search_mode='hybrid', emb_model='emb'), borrowed)
            service.close()
            self.assertEqual(borrowed.closed, 0)

    def test_agent_accepts_real_fragment_ids_and_preserves_the_source_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'base.txt': BASE})
            rag = create_rag(config(tmp))
            fragments = rag.search('оплачивает', SearchFilters())
            fragment = fragments[0]
            quote = 'Покупатель оплачивает товар в течение 30 календарных дней.'
            model = ScriptedModel(analyze={'query': 'оплачивает', 'filters': {}},
                assess={'decision': 'answer', 'selected_chunk_ids': [fragment.chunk_id], 'missing_information': []},
                draft=candidate('Оплата в течение 30 календарных дней.', quote, fragment.chunk_id))
            result = LegalAgent(rag, model).answer('Какой срок оплаты?')
            self.assertEqual(result.verification, 'passed')
            self.assertEqual(result.sources, fragments)

    def test_real_preflight_does_not_initialize_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            questions = Path(tmp) / 'questions.csv'
            questions.write_text('id,question\n1,адрес\n')
            with patch.dict(os.environ, {'LLM_BASE_URL': 'http://unused', 'LLM_API_KEY': 'key', 'LLM_MODEL': 'model',
                    'RETRIEVER_FACTORY': 'rag.factory:create_retriever'}, clear=True), \
                    patch('rag.factory.create_rag', side_effect=AssertionError('index must not start')):
                result = preflight(tmp, questions)
            self.assertFalse(result['index_initialized'])

    def test_flat_export_has_clean_import_default_factory_and_identical_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = corpus(root)
            cfg = config(root)
            expected = [asdict(f) for f in create_rag(cfg).search('адрес', SearchFilters())]
            output = build_submission(root / 'submission.zip')
            target = root / 'export'
            target.mkdir()
            with ZipFile(output) as archive:
                self.assertTrue(all('/' not in name for name in archive.namelist()))
                self.assertEqual(archive.read('legal_types.py'), Path('legal_types.py').read_bytes())
                archive.extractall(target)
            (root / 'questions.csv').write_text('id,question\n1,адрес\n')
            env = {k: v for k, v in os.environ.items() if not k.startswith(('RAG_', 'LLM_', 'OPENAI_', 'RETRIEVER_'))}
            env.update(PYTHONPATH=str(target), DATA_DIR=str(root), RAG_SEARCH_MODE='bm25', RAG_RERANK_ENABLED='false',
                       RAG_INDEX_DIR=str(root / 'export-index'), LLM_BASE_URL='http://unused', LLM_API_KEY='key', LLM_MODEL='model')
            result = subprocess.run([sys.executable, 'solution.py', '--check'], cwd=target, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((target / 'submission.csv').exists())
            self.assertFalse((root / 'export-index').exists())
            script = """
import json, time
from pathlib import Path
from dataclasses import asdict
from agent_factory import retriever_factory
from legal_types import SearchFilters
import os
rag = retriever_factory()(data_dir=Path(os.environ['DATA_DIR']), deadline=time.monotonic()+5)
print(json.dumps([asdict(f) for f in rag.search('адрес', SearchFilters())], ensure_ascii=False))
rag.close()
"""
            result = subprocess.run([sys.executable, '-c', script], cwd=target, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(json.dumps(expected)))

    def test_web_lifespan_readiness_source_view_and_cleanup(self):
        from fastapi.testclient import TestClient
        from presentations.app import create_app, rag_lifespan
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            rag = create_rag(config(tmp))
            app = create_app(lifespan=rag_lifespan)
            with patch('rag.factory.create_retriever', return_value=rag) as factory, \
                    patch('agent.factory.create_agent', return_value=object()):
                with TestClient(app) as client:
                    self.assertEqual(client.get('/system/ready').json(), {'ready': True})
                    doc = next(iter(rag.index.documents.values()))
                    response = client.get('/documents/' + doc.document_id)
                    self.assertEqual(response.json()['text'], doc.raw_text)
                    self.assertEqual(client.get('/documents/missing').status_code, 404)
                    self.assertEqual(factory.call_count, 1)
                    app.state.rag_ready = False
                    self.assertEqual(client.get('/system/ready').status_code, 503)
            self.assertTrue(rag._closed)

    def test_exported_csv_runs_real_rag_against_local_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus(root, {'base.txt': BASE})
            fragment = create_rag(config(root)).search('оплачивает', SearchFilters())[0]
            model = ScriptedModel(analyze={'query': 'оплачивает', 'filters': {}},
                assess={'decision': 'answer', 'selected_chunk_ids': [fragment.chunk_id], 'missing_information': []},
                draft=candidate('Оплата в течение 30 календарных дней.',
                                'Покупатель оплачивает товар в течение 30 календарных дней.', fragment.chunk_id))
            requests = []
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    requests.append(self.path)
                    if self.path.endswith('/embeddings'):
                        body = {'data': [{'index': i, 'embedding': [1, 2, 3]} for i in range(len(payload['input']))]}
                    elif self.path.endswith('/rerank'):
                        body = {'results': [{'index': i, 'relevance_score': 1} for i in range(payload['top_n'])]}
                    else:
                        stage = next(s for s, task in TASKS.items() if task in payload['messages'][0]['content'])
                        body = {'choices': [{'message': {'content': json.dumps(model.complete(stage, {}))}}]}
                    content = json.dumps(body).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            target = root / 'export'
            target.mkdir()
            with ZipFile(build_submission(root / 'submission.zip')) as archive:
                archive.extractall(target)
            (root / 'questions.csv').write_text('id,question\n1,Какой срок оплаты?\n', encoding='utf-8')
            env = {'PATH': os.defpath, 'PYTHONPATH': str(target), 'DATA_DIR': str(root),
                   'LLM_BASE_URL': f'http://127.0.0.1:{server.server_port}/custom', 'LLM_API_KEY': 'test',
                   'LLM_MODEL': 'generator', 'EMB_MODEL': 'emb', 'RERANKER_MODEL': 'rank',
                   'RAG_INDEX_DIR': str(root / 'export-index'), 'TOP_K': '40', 'RAG_API_MAX_RETRIES': '0', 'LLM_RETRIES': '0'}
            try:
                result = subprocess.run([sys.executable, 'solution.py'], cwd=target, env=env,
                                        capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                with (target / 'submission.csv').open(encoding='utf-8', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(rows[0]['id'], '1')
                self.assertIn('30 календарных дней', rows[0]['answer'])
                self.assertEqual(json.loads(result.stdout)['technical_errors'], 0)
                self.assertEqual(set(requests), {'/custom/embeddings', '/custom/rerank', '/custom/chat/completions'})
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_web_failed_agent_construction_closes_index(self):
        from fastapi.testclient import TestClient
        from presentations.app import create_app, rag_lifespan
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            rag = create_rag(config(tmp))
            with patch('rag.factory.create_retriever', return_value=rag), \
                    patch('agent.factory.create_agent', side_effect=RuntimeError('bad model')), self.assertRaises(RuntimeError):
                with TestClient(create_app(lifespan=rag_lifespan)):
                    pass
            self.assertTrue(rag._closed)
