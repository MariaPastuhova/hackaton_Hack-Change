from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from rag.contracts import ModelUnavailableError
from rag.index import LocalIndexStore, load_or_build_index
from rag_support import Models, config, corpus, BASE


class RagIndexTests(unittest.TestCase):
    def test_cache_reuse_repacking_and_search_settings_do_not_reembed(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            models = Models()
            cfg = config(tmp, search_mode='hybrid', emb_model='embed-model')
            first = load_or_build_index(cfg.kb_path, cfg, models)
            calls = len(models.embed_calls)
            zip_path = Path(tmp) / 'kb.zip'
            with ZipFile(zip_path, 'w') as z:
                for path in reversed(sorted(cfg.kb_path.iterdir())):
                    z.writestr(path.name, path.read_bytes())
            second = load_or_build_index(zip_path, replace(cfg, top_k=5, context_mode='chunks'), models)
            self.assertEqual(len(models.embed_calls), calls)
            self.assertEqual(first.manifest['index_key'], second.manifest['index_key'])
            self.assertEqual(first.chunks, second.chunks)
            self.assertFalse(second.embeddings.flags.writeable)
            with self.assertRaises(TypeError):
                second.documents['extra'] = None
            with patch('rag.index.METADATA_VERSION', 'metadata-only-new-version'):
                metadata_update = load_or_build_index(zip_path, cfg, models)
            self.assertNotEqual(first.manifest['index_key'], metadata_update.manifest['index_key'])
            self.assertEqual(len(models.embed_calls), calls)
            load_or_build_index(zip_path, replace(cfg, emb_model='other-model'), models)
            self.assertGreater(len(models.embed_calls), calls)

    def test_corruption_is_detected_and_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            models = Models()
            cfg = config(tmp, search_mode='hybrid', emb_model='embed-model')
            index = load_or_build_index(cfg.kb_path, cfg, models)
            path = cfg.index_dir / index.manifest['index_key']
            for name in ('embeddings.npy', 'chunks.jsonl', 'documents.jsonl', 'relations.json'):
                with self.subTest(name=name):
                    (path / name).write_bytes(b'broken')
                    with self.assertLogs('rag.index', level='WARNING'):
                        rebuilt = load_or_build_index(cfg.kb_path, cfg, models)
                    self.assertEqual(index.chunks, rebuilt.chunks)
            # Detect invalid numeric contents even when the file checksum is updated.
            invalid = np.array(index.embeddings, copy=True)
            invalid[0, 0] = float('nan')
            np.save(path / 'embeddings.npy', invalid)
            from hashlib import sha256
            manifest = json.loads((path / 'manifest.json').read_text())
            manifest['checksums']['embeddings.npy'] = sha256((path / 'embeddings.npy').read_bytes()).hexdigest()
            (path / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                LocalIndexStore().load(path, {'index_key': index.manifest['index_key']})

    def test_lexical_fallback_is_explicit_and_completed_on_next_start(self):
        class Unavailable(Models):
            def embed(self, texts, deadline):
                raise ModelUnavailableError('private failure')
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            cfg = config(tmp, search_mode='hybrid', emb_model='embed-model')
            with self.assertLogs('rag.index', level='WARNING'):
                index = load_or_build_index(cfg.kb_path, cfg, Unavailable())
            self.assertFalse(index.manifest['dense_available'])
            self.assertIsNone(index.embeddings)
            ready = load_or_build_index(cfg.kb_path, cfg, Models())
            self.assertTrue(ready.manifest['dense_available'])
            with tempfile.TemporaryDirectory() as other:
                with self.assertRaises(RuntimeError):
                    load_or_build_index(cfg.kb_path, replace(cfg, search_mode='dense', index_dir=Path(other)), Unavailable())

    def test_expired_initialization_never_calls_models_or_writes_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            models = Models()
            cfg = config(tmp, search_mode='dense', emb_model='emb')
            with self.assertRaises(TimeoutError):
                load_or_build_index(cfg.kb_path, cfg, models, time.monotonic() - 1)
            self.assertFalse(models.embed_calls)
            self.assertFalse(cfg.index_dir.exists())
