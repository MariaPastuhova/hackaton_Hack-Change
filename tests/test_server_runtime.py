"""Server entry-point checks with a local HTTP double, never a real model."""
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import types
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from agent.factory import create_server_agent, retriever_factory
from legal_types import AgentResult
from agent.llm_client import ModelConfig, ProxyLLM, TASKS
from submission.solution import run_csv, preflight
from test_agent import ScriptedModel


class ServerRuntimeTests(unittest.TestCase):
    def test_invalid_url_and_embedded_credentials_rejected(self):
        for url in ('file:///tmp/model', 'https://user:secret@host/v1',
                    'https://host/v1?key=secret', 'https://host/v1#secret', 'host/v1',
                    'http://localhost:not-a-port/v1', 'http://localhost:99999/v1',
                    'http://localhost:0/v1'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                ProxyLLM(ModelConfig(url, 'key', 'model'))

    def test_check_rejects_invalid_proxy_ports_before_network_or_index(self):
        for port in ('not-a-port', '99999'):
            with self.subTest(port=port), patch.dict(os.environ, {
                    'LLM_BASE_URL': 'http://localhost:' + port + '/v1',
                    'LLM_API_KEY': 'key', 'LLM_MODEL': 'model'}, clear=True), \
                    patch('agent.llm_client.urlopen') as request, \
                    patch('submission.solution.retriever_factory') as load:
                with self.assertRaisesRegex(ValueError, 'port'):
                    preflight('missing', 'missing.csv')
                request.assert_not_called()
                load.assert_not_called()

    def test_numeric_environment_placeholders_use_defaults(self):
        with patch.dict(os.environ, {'LLM_BASE_URL': 'http://localhost/v1',
                'LLM_API_KEY': 'key', 'LLM_MODEL': 'model', 'MAX_TOKENS': 'MAX_TOKENS',
                'TEMPERATURE': 'TEMPERATURE'}, clear=True):
            config = ModelConfig.from_env()
        self.assertEqual(config.max_tokens, 2048)
        self.assertEqual(config.temperature, 0)

    def test_invalid_factory_specification_rejected(self):
        for value in ('other..module:build', '1module:build', 'factory', 'factory:', 'factory:1'):
            with patch.dict(os.environ, {'RETRIEVER_FACTORY': value}), self.assertRaises(ValueError):
                retriever_factory()

    def test_package_factory_loads_and_is_called_exactly_once(self):
        module = types.ModuleType('fixture.factory')
        from unittest.mock import Mock
        rag = Mock(spec=['search', 'close'])
        module.create_retriever = Mock(return_value=rag)
        with patch.dict(sys.modules, {'fixture.factory': module}), patch.dict(os.environ, {
                'RETRIEVER_FACTORY': 'fixture.factory:create_retriever',
                'LLM_BASE_URL': 'http://unused.invalid', 'LLM_API_KEY': 'key', 'LLM_MODEL': 'model'}, clear=True):
            deadline = time.monotonic() + 10
            agent = create_server_agent('explicit-data', deadline)
            self.assertIs(agent.retriever, rag)
            module.create_retriever.assert_called_once_with(data_dir=Path('explicit-data'), deadline=deadline)
            rag.close.assert_not_called()

    def test_missing_package_factory_is_an_import_error(self):
        with patch.dict(os.environ, {'RETRIEVER_FACTORY': 'missing_package.factory:build'}):
            with self.assertRaises(ModuleNotFoundError):
                retriever_factory()

    def test_expired_startup_budget_does_not_initialize_index(self):
        with patch('agent.factory.ProxyLLM'), patch('agent.factory.ModelConfig'), \
                patch('agent.factory.retriever_factory') as loader:
            with self.assertRaises(TimeoutError):
                create_server_agent('data', time.monotonic() - 1)
        loader.return_value.assert_not_called()

    def test_each_question_has_its_own_deadline(self):
        deadlines = []
        class Agent:
            def answer_with_deadline(self, question, history, deadline):
                deadlines.append(deadline)
                return AgentResult('answered', 'Ответ')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            (root / 'in.csv').write_text('id,question\n1,a\n2,b\n', encoding='utf-8')
            started = time.monotonic()
            with redirect_stderr(io.StringIO()):
                run_csv(Agent(), root / 'in.csv', root / 'out.csv', question_timeout_seconds=2)
        self.assertEqual(len(deadlines), 2)
        self.assertTrue(all(started < value < started + 3 for value in deadlines))

    def test_clean_directory_cli_with_http_proxy_double(self):
        model = ScriptedModel()
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                stage = next(s for s, task in TASKS.items() if task in payload['messages'][0]['content'])
                requests.append((self.path, payload['model'], stage))
                result = model.complete(stage, {})
                body = json.dumps({'choices': [{'message': {'content': json.dumps(result)}}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                root = Path(directory)
                source = Path(__file__).resolve().parents[1]
                shutil.copy2(source / 'legal_types.py', root)
                shutil.copytree(source / 'backend' / 'agent', root / 'agent')
                shutil.copytree(source / 'submission', root / 'submission')
                (root / 'rag').mkdir()
                (root / 'rag' / '__init__.py').touch()
                (root / 'rag' / 'config.py').write_text(
                    'def resolve_kb_path(data_dir, explicit_path=None):\n'
                    '    assert (data_dir / "knowledge-base").is_dir()\n'
                    '    return data_dir / "knowledge-base"\n', encoding='utf-8')
                (root / 'fixture').mkdir()
                (root / 'fixture' / '__init__.py').touch()
                (root / 'fixture' / 'factory.py').write_text(
                    'from pathlib import Path\n'
                    'from agent.mock import MockRAG\n'
                    'class FixtureRetriever:\n'
                    '    def search(self, query, filters, top_k=8):\n'
                    '        return MockRAG().search(query, filters, top_k)\n'
                    '    def close(self):\n'
                    '        with Path("close_calls").open("a") as f: f.write("1")\n'
                    'def create_retriever(*, data_dir, deadline):\n'
                    '    with Path("factory_calls").open("a") as f: f.write("1")\n'
                    '    return FixtureRetriever()\n', encoding='utf-8')
                (root / 'data' / 'knowledge-base').mkdir(parents=True)
                with (root / 'data' / 'questions.csv').open('w', encoding='utf-8-sig', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['id', 'question'])
                    writer.writerow(['001', 'Какой срок?\nС учётом договора.'])
                    writer.writerow(['002', 'Какой срок?'])
                env = {k: v for k, v in os.environ.items() if not k.startswith(('LLM_', 'OPENAI_'))}
                env.update(LLM_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',
                           LLM_API_KEY='test-secret-not-for-logs', LLM_MODEL='fixture-model',
                           RETRIEVER_FACTORY='fixture.factory:create_retriever',
                           TOP_K='40', AGENT_RETRIEVAL_TOP_K='8', RAG_KB_PATH='',
                           RAG_CONTEXT_TOKENS='64000', LLM_CONTEXT_WINDOW='1000000',
                           DATA_DIR='data', MAX_TOKENS='1000', TEMPERATURE='0')
                env.pop('PYTHONPATH', None)
                def run(*args):
                    return subprocess.run([sys.executable, '-X', 'utf8', '-m', 'submission.solution', *args],
                                          cwd=root, env=env, capture_output=True, text=True,
                                          encoding='utf-8', timeout=20)
                check = run('--check')
                self.assertEqual(check.returncode, 0, check.stderr)
                self.assertFalse(json.loads(check.stdout)['model_called'])
                self.assertEqual(requests, [])
                self.assertFalse((root / 'submission.csv').exists())
                self.assertFalse((root / 'factory_calls').exists())
                completed = run('--time-budget', '15')
                self.assertEqual(completed.returncode, 0, completed.stderr)
                stats = json.loads(completed.stdout)
                self.assertEqual(stats['technical_errors'], 0)
                self.assertEqual(stats['attempted'], 2)
                self.assertEqual((root / 'factory_calls').read_text(), '1')
                self.assertEqual((root / 'close_calls').read_text(), '1')
                with (root / 'submission.csv').open(encoding='utf-8', newline='') as f:
                    reader = csv.DictReader(f)
                    self.assertEqual(reader.fieldnames, ['id', 'answer'])
                    rows = list(reader)
                self.assertEqual([r['id'] for r in rows], ['001', '002'])
                self.assertTrue(all('30' in r['answer'] for r in rows))
                self.assertEqual(len(requests), 8)
                self.assertTrue(all(path == '/v1/chat/completions' for path, _, _ in requests))
                self.assertNotIn(env['LLM_API_KEY'], completed.stdout + completed.stderr)
                rejected = run('--time-budget', '1200')
                self.assertEqual(rejected.returncode, 2)
                env['RETRIEVER_FACTORY'] = 'missing_retriever:create_retriever'
                failed = run('--check')
                self.assertEqual(failed.returncode, 1)
                self.assertNotIn('Traceback', failed.stderr)
                self.assertNotIn(env['LLM_API_KEY'], failed.stderr)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()

