"""Configuration parity across direct construction, server startup and --check."""
import os
from pathlib import Path
import tempfile
import time
import sys
import types
import unittest
from unittest.mock import patch

from agent.config import AgentConfig
from agent.factory import create_agent, create_server_agent
from agent.mock import MockRAG
from submission.solution import preflight
from test_agent import ScriptedModel


MODEL_ENV = {'LLM_BASE_URL': 'http://unused.invalid/v1',
             'LLM_API_KEY': 'test', 'LLM_MODEL': 'test', 'TOP_K': '40'}


class RecordingRetriever:
    def __init__(self):
        self.limits = []

    def search(self, query, filters, top_k=8):
        self.limits.append(top_k)
        return MockRAG().search(query, filters, top_k)


class AgentConfigTests(unittest.TestCase):
    def test_both_factories_and_check_ignore_search_top_k(self):
        for configured, expected in [('', 8), ('12', 12)]:
            env = {**MODEL_ENV, 'AGENT_RETRIEVAL_TOP_K': configured}
            with self.subTest(configured=configured), patch.dict(os.environ, env, clear=True), \
                    tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'knowledge-base.zip').touch()
                questions = root / 'questions.csv'
                questions.touch()
                for server in (False, True):
                    rag = RecordingRetriever()
                    with patch('agent.factory.retriever_factory', return_value=lambda **kw: rag):
                        agent = (create_server_agent(root, time.monotonic() + 5) if server
                                 else create_agent(retriever=rag))
                    agent.model = ScriptedModel()
                    self.assertEqual(agent.answer('Срок?').verification, 'passed')
                    self.assertEqual(rag.limits, [expected])
                module = types.ModuleType('rag.config')
                module.resolve_kb_path = lambda data_dir, explicit_path=None: data_dir / 'knowledge-base.zip'
                with patch.dict(sys.modules, {'rag.config': module}), \
                        patch('submission.solution.retriever_factory') as load:
                    self.assertFalse(preflight(root, questions)['index_initialized'])
                    load.return_value.assert_not_called()
                self.assertEqual(os.environ['TOP_K'], '40')

    def test_invalid_agent_limit_rejected_in_all_paths(self):
        for value in ('0', '31', '1.5', 'abc', 'AGENT_RETRIEVAL_TOP_K'):
            with self.subTest(value=value), patch.dict(os.environ,
                    {**MODEL_ENV, 'AGENT_RETRIEVAL_TOP_K': value}, clear=True):
                for call in (AgentConfig.from_env, lambda: create_agent(retriever=RecordingRetriever()),
                             lambda: create_server_agent('data', time.monotonic() + 5),
                             lambda: preflight('data', 'questions.csv')):
                    with self.assertRaisesRegex(ValueError, 'AGENT_RETRIEVAL_TOP_K'):
                        call()

    def test_context_settings_reach_both_factories_and_preflight(self):
        env = {**MODEL_ENV, 'LLM_CONTEXT_WINDOW': '80000', 'RAG_CONTEXT_TOKENS': '16000'}
        with patch.dict(os.environ, env, clear=True):
            for server in (False, True):
                rag = RecordingRetriever()
                with patch('agent.factory.retriever_factory', return_value=lambda **kw: rag):
                    agent = (create_server_agent('data', time.monotonic() + 5) if server
                             else create_agent(retriever=rag))
                self.assertEqual(agent.config.llm_context_window, 80000)
                self.assertEqual(agent.config.rag_context_tokens, 16000)
            for name in ('LLM_CONTEXT_WINDOW', 'RAG_CONTEXT_TOKENS'):
                for value in ('0', '-1', '1.5', 'invalid'):
                    with self.subTest(name=name, value=value), patch.dict(os.environ, {name: value}):
                        with self.assertRaises(ValueError):
                            preflight('missing', 'missing.csv')
