"""Regressions for effective requirement dates and bounded chunk context."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.dates import condition_state, temporal_missing, validate_fragment
from agent.service import LegalAgent
from legal_types import RetrievalLimitError, SearchFilters
from rag.index import load_or_build_index
from rag.ingestion import extract_metadata
from rag.service import create_rag
from rag_support import LETTER, Models, config, corpus
from test_agent import ScriptedModel, candidate


class RagRegressionTests(unittest.TestCase):
    def test_letter_effective_date_does_not_require_a_contract_signature_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'letter.txt': LETTER})
            rag = create_rag(config(tmp))
            filters = SearchFilters(event_date='2025-05-01')
            fragment, = rag.search('санкционная', filters)
            self.assertEqual(condition_state(fragment, filters), ('applicable', []))
            self.assertEqual(condition_state(fragment, SearchFilters(event_date='2025-04-20')),
                             ('not_applicable', []))
            self.assertEqual(condition_state(fragment, SearchFilters(event_date='2025-04-21')),
                             ('applicable', []))
            self.assertEqual(condition_state(fragment, SearchFilters()), ('unknown', ['legal_as_of']))
            quote = 'обязательна санкционная проверка.'
            draft = candidate('Перед подписанием договора обязательна санкционная проверка.', quote, fragment.chunk_id)
            self.assertEqual(temporal_missing(draft, [fragment], filters), [])
            question = 'Какие проверки нужны по состоянию на 2025-05-01?'
            model = ScriptedModel(
                analyze={'query': 'санкционная', 'filters': {'event_date': '2025-05-01'},
                         'filter_evidence': {'event_date': question}},
                assess={'decision': 'answer', 'selected_chunk_ids': [fragment.chunk_id], 'missing_information': []},
                draft=draft)
            result = LegalAgent(rag, model).answer(question)
            self.assertEqual(result.status, 'answered')
            self.assertEqual(result.verification, 'passed')
            self.assertNotIn('contract_signed', result.missing_information)

    def test_old_letter_metadata_snapshot_is_replaced_and_vectors_are_reused(self):
        def old_metadata(document):
            doc = extract_metadata(document)
            return replace(doc, date_conditions=tuple(replace(c, event_kind='contract_signed') for c in doc.date_conditions))

        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'letter.txt': LETTER})
            cfg = config(tmp, search_mode='hybrid', emb_model='emb')
            models = Models()
            with patch('rag.index.METADATA_VERSION', 'grounded-metadata-2'), \
                    patch('rag.ingestion.extract_metadata', side_effect=old_metadata):
                old = load_or_build_index(cfg.kb_path, cfg, models)
            old_calls = len(models.embed_calls)
            self.assertEqual(next(iter(old.documents.values())).date_conditions[0].event_kind, 'contract_signed')
            new = load_or_build_index(cfg.kb_path, cfg, models)
            self.assertEqual(new.manifest['metadata_version'], 'grounded-metadata-3')
            self.assertNotEqual(old.manifest['index_key'], new.manifest['index_key'])
            self.assertEqual(next(iter(new.documents.values())).date_conditions[0].event_kind, 'legal_as_of')
            self.assertEqual(len(models.embed_calls), old_calls)

    def test_chunks_returns_original_anchor_in_a_large_unnumbered_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            padding = ''.join(f'Справочный абзац {i}: общие сведения о работе организации.\n' for i in range(400))
            raw = 'Большой источник\n' + padding + '\nУникальныйякорь описывает порядок выдачи копий.\n' + padding
            self.assertGreater(len(raw), 37000)
            corpus(tmp, {'large.txt': raw})
            cfg = config(tmp, context_mode='chunks', reranker_top_n=1)
            rag = create_rag(cfg)
            fragment, = rag.search('Уникальныйякорь', SearchFilters(), 1)
            original = next(c for c in rag.index.chunks if c.chunk_id == fragment.chunk_id)
            self.assertEqual((fragment.start_char, fragment.end_char), (original.start_char, original.end_char))
            self.assertLessEqual(len(fragment.text), cfg.chunk_max_chars)
            self.assertEqual(fragment.text, raw[fragment.start_char:fragment.end_char])
            self.assertEqual(fragment.clause, None)
            validate_fragment(fragment)
            parent, = create_rag(replace(cfg, context_mode='parent')).search('Уникальныйякорь', SearchFilters(), 1)
            self.assertEqual(parent.text, raw)

    def test_chunks_keeps_a_separate_exception_as_a_complete_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            padding = 'Самостоятельный справочный абзац без дополнительных требований.\n' * 200
            rule = 'Уникальныйякорь разрешает выдачу копий сотрудникам.\n'
            exception = 'Исключение: правило не применяется к документам с ограниченным доступом.\n'
            raw = 'Большой источник\n' + padding + rule + padding + exception
            corpus(tmp, {'large.txt': raw})
            rag = create_rag(config(tmp, context_mode='chunks', reranker_top_n=1, top_k=1))
            with self.assertRaises(RetrievalLimitError) as raised:
                rag.search('Уникальныйякорь', SearchFilters(), 1)
            self.assertEqual(raised.exception.required_top_k, 2)
            fragments = rag.search('Уникальныйякорь', SearchFilters(), 2)
            self.assertEqual(len(fragments), 2)
            self.assertTrue(any('Уникальныйякорь' in f.text for f in fragments))
            self.assertTrue(any(exception in f.text for f in fragments))
            self.assertTrue(all(len(f.text) <= rag.config.chunk_max_chars for f in fragments))
            for fragment in fragments:
                validate_fragment(fragment)
                self.assertEqual(fragment.text, raw[fragment.start_char:fragment.end_char])

    def test_chunks_keeps_list_introduction_without_an_independent_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            intro = '1. Выдача копий допускается только при условии согласования:\n'
            raw = ('Правила\n' + intro + '1.1. Уникальныйякорь определяет действия ответственного лица.\n'
                   '2. Независимый раздел\n2.1. Другие правила.\n')
            corpus(tmp, {'rules.txt': raw})
            rag = create_rag(config(tmp, context_mode='chunks', reranker_top_n=1))
            fragments = rag.search('Уникальныйякорь', SearchFilters(), 2)
            self.assertTrue(any(intro in f.text for f in fragments))
            self.assertTrue(any('Уникальныйякорь' in f.text for f in fragments))
            self.assertFalse(any('Независимый раздел' in f.text for f in fragments))
