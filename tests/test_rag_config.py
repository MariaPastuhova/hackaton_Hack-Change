import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag.config import ProxyConfig, RagConfig, resolve_kb_path


class RagConfigTests(unittest.TestCase):
    def test_resolver_order_explicit_priority_and_no_environment_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'knowledge-base').mkdir()
            self.assertEqual(resolve_kb_path(root), root / 'knowledge-base')
            for filename in ('knowledge_base.zip', 'kb.zip', 'knowledge-base.zip'):
                (root / filename).touch()
                self.assertEqual(resolve_kb_path(root), root / filename)
            with patch.dict(os.environ, {'DATA_DIR': '/missing'}):
                self.assertEqual(resolve_kb_path(root, root / 'kb.zip'), root / 'kb.zip')
            with self.assertRaises(FileNotFoundError):
                resolve_kb_path(root, root / 'missing.zip')
            with self.assertRaises(FileNotFoundError):
                resolve_kb_path(root, root / 'knowledge-base')

    def test_strict_env_and_independent_limits(self):
        cfg = RagConfig.from_env({'RAG_SEARCH_MODE': 'bm25', 'RAG_RERANK_ENABLED': 'false', 'TOP_K': '40'})
        self.assertEqual(cfg.top_k, 40)
        self.assertEqual(cfg.search_timeout_seconds, 60)
        for key, value in [('TOP_K', 'forty'), ('RAG_RERANK_ENABLED', 'maybe'),
                           ('RAG_CHUNK_TARGET_CHARS', '4000'), ('RAG_CHUNK_OVERLAP_CHARS', '1800'),
                           ('RAG_SEARCH_TIMEOUT_SECONDS', 'nan'), ('RAG_RRF_K', '0'), ('CHUNKER', 'unknown')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                RagConfig.from_env({'RAG_SEARCH_MODE': 'bm25', key: value})
        with self.assertRaisesRegex(ValueError, 'EMB_MODEL'):
            RagConfig.from_env({})

    def test_proxy_aliases_and_ports(self):
        cfg = ProxyConfig.from_env({'LLM_BASE_URL': ' ', 'BASE_URL': 'http://proxy:8000/custom',
            'OPENAI_BASE_URL': 'http://other', 'OPENAI_API_KEY': 'secret', 'EMB_MODEL': 'emb'}, require_rerank=False)
        self.assertEqual(cfg.base_url, 'http://proxy:8000/custom')
        self.assertNotIn('secret', repr(cfg))
        for url in ('http://host:0', 'http://host:xyz', 'http://host:65536', 'http://u:p@host',
                    'http://host?secret=x', 'http://host#x', 'file:///tmp/data'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                ProxyConfig(url, 'key')

    def test_separate_rag_endpoint_does_not_change_generator_credentials(self):
        from agent.llm_client import ModelConfig
        env = {'LLM_BASE_URL': 'https://integrate.api.nvidia.com/v1',
               'LLM_API_KEY': 'generator-secret', 'LLM_MODEL': 'generator',
               'RAG_BASE_URL': 'http://127.0.0.1:8081/v1', 'RAG_API_KEY': 'retrieval-secret',
               'EMB_MODEL': 'BAAI/bge-m3', 'RERANKER_MODEL': 'Qwen/Qwen3-Reranker-8B'}
        with patch.dict(os.environ, env, clear=True):
            rag = ProxyConfig.from_env()
            generator = ModelConfig.from_env()
        self.assertEqual(rag.base_url, env['RAG_BASE_URL'])
        self.assertEqual(rag.api_key, env['RAG_API_KEY'])
        self.assertEqual(generator.base_url, env['LLM_BASE_URL'])
        self.assertEqual(generator.api_key, env['LLM_API_KEY'])
        self.assertNotIn(env['RAG_API_KEY'], repr(rag))

    def test_empty_rag_overrides_preserve_the_platform_shared_proxy(self):
        rag = ProxyConfig.from_env({'RAG_BASE_URL': ' ', 'RAG_API_KEY': '',
            'LLM_BASE_URL': 'http://platform/v1', 'LLM_API_KEY': 'platform-key',
            'EMB_MODEL': 'emb', 'RERANKER_MODEL': 'rank'})
        self.assertEqual(rag.base_url, 'http://platform/v1')
        self.assertEqual(rag.api_key, 'platform-key')

    def test_rag_can_be_used_without_generator_configuration(self):
        rag = ProxyConfig.from_env({'RAG_BASE_URL': 'http://retrieval/v1',
            'RAG_API_KEY': 'retrieval-key', 'EMB_MODEL': 'emb'}, require_rerank=False)
        self.assertEqual(rag.base_url, 'http://retrieval/v1')
        self.assertEqual(rag.api_key, 'retrieval-key')

    def test_resolver_import_is_lightweight_and_never_reads_env(self):
        script = """
import os, socket, sys
from unittest.mock import patch
with patch.dict(os.environ, {'RAG_SEARCH_MODE': 'invalid'}, clear=True), patch.object(socket, 'socket', side_effect=AssertionError):
    import rag.config
assert 'numpy' not in sys.modules
assert 'rag.index' not in sys.modules
"""
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
