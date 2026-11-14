"""Startup cleanup, resolver handoff and side-effect-free core imports."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

from agent.factory import create_server_agent
from legal_types import AgentResult
from submission.solution import main, preflight
from test_agent_config import MODEL_ENV


class LifecycleTests(unittest.TestCase):
    def test_csv_closes_resources_on_success_and_processing_failure(self):
        for failure in (False, True):
            agent = Mock()
            stats = {'rows': 2}
            with self.subTest(failure=failure), patch('sys.argv', ['solution']), \
                    patch('submission.solution.build_agent', return_value=agent), \
                    patch('submission.solution.run_csv', return_value=stats,
                          side_effect=RuntimeError('private') if failure else None), \
                    redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                if failure:
                    with self.assertRaises(SystemExit):
                        main()
                else:
                    main()
                agent.retriever.close.assert_called_once_with()

    def test_late_startup_closes_returned_retriever(self):
        deadline = time.monotonic() + 10
        for expired in (False, True):
            retriever = Mock(spec=['close', 'search'] if expired else ['close'])
            with self.subTest(expired=expired), patch.dict(os.environ, MODEL_ENV, clear=True), \
                    patch('agent.factory.retriever_factory', return_value=lambda **kw: retriever), \
                    patch('agent.factory.time.monotonic', side_effect=[deadline - 1, deadline + 1] if expired else [deadline - 1]):
                with self.assertRaises(TimeoutError if expired else TypeError):
                    create_server_agent('data', deadline)
                retriever.close.assert_called_once_with()

    def test_preflight_delegates_explicit_path_and_propagates_resolver_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / 'questions.csv'
            questions.touch()
            (root / 'knowledge-base.zip').touch()
            module = types.ModuleType('rag.config')
            module.resolve_kb_path = Mock(return_value=Path('/external/archive.zip'))
            env = {**MODEL_ENV, 'RAG_KB_PATH': '/external/archive.zip', 'DATA_DIR': '/wrong-data'}
            with patch.dict(os.environ, env, clear=True), \
                    patch.dict(sys.modules, {'rag.config': module}), \
                    patch('submission.solution.retriever_factory') as load:
                self.assertEqual(preflight(root, questions)['configuration'], 'ok')
                module.resolve_kb_path.assert_called_once_with(root, explicit_path='/external/archive.zip')
                load.return_value.assert_not_called()
                module.resolve_kb_path.side_effect = FileNotFoundError('Explicit KB missing')
                with self.assertRaises(FileNotFoundError):
                    preflight(root, questions)
                self.assertEqual(load.call_count, 1)

    def test_core_imports_without_framework_environment_or_network(self):
        root = Path(__file__).resolve().parents[1]
        script = '''
import os, socket, sys, urllib.request
def forbidden(*args, **kwargs):
    raise AssertionError('Import side effect')
os.getenv = forbidden
socket.socket = forbidden
import agent
import submission.solution
assert not any(name in sys.modules for name in
               ('fastapi', 'sqlalchemy', 'settings', 'agent.mock', 'rag'))
'''
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-c', script], cwd=directory,
                env={'PYTHONPATH': str(root) + os.pathsep + str(root / 'backend')},
                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
