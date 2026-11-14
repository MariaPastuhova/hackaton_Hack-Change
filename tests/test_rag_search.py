from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from agent.dates import validate_fragment
from legal_types import EventDate, RetrievalLimitError, SearchFilters
from rag.context import merge_ranges
from rag.contracts import ModelUnavailableError, SourceRange
from rag.retrieval import reciprocal_rank_fusion
from rag.service import create_rag
from rag_support import Models, config, corpus, BASE, AMENDMENT, OLD, NEW, LETTER


class RagSearchTests(unittest.TestCase):
    def test_groups_offsets_ids_deadlines_and_unknown_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            for mode in ('parent', 'chunks', 'documents'):
                rag = create_rag(config(tmp, context_mode=mode))
                with self.subTest(mode=mode):
                    with self.assertRaises(RetrievalLimitError) as raised:
                        rag.search('адрес', SearchFilters(), 1)
                    self.assertGreaterEqual(raised.exception.required_top_k, 2)
                    first = rag.search('адрес', SearchFilters())
                    second = rag.search('адрес доставки', SearchFilters())
                    self.assertTrue(any(f.amends_document_id for f in first))
                    for fragment in first + second:
                        validate_fragment(fragment)
                        raw = rag.index.documents[fragment.document_id].raw_text
                        self.assertEqual(fragment.text, raw[fragment.start_char:fragment.end_char])
                    known = rag.search('адрес', SearchFilters(dates=(EventDate('specification_signed', '2024-10-01', '01.10.2024'),)))
                    self.assertTrue(any(f.amends_document_id for f in known))
                    id_text = {f.chunk_id: (f.document_id, f.text) for f in first + second + known}
                    self.assertEqual(len(id_text), len({(f.document_id, f.start_char, f.end_char) for f in first + second + known}))
                    self.assertTrue(any(c.operator == 'gt' for f in first for c in f.date_conditions))
            with self.assertRaises(TimeoutError):
                rag.search_with_deadline('адрес', SearchFilters(), 8, time.monotonic() - 1)
            self.assertEqual(rag.search('нетсовпаденийсовсем', SearchFilters()), [])

    def test_historical_alternatives_and_modifier_of_added_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'old.txt': OLD, 'new.txt': NEW, 'letter.txt': LETTER})
            rag = create_rag(config(tmp))
            fragments = rag.search('согласование', SearchFilters(event_date='2024-01-01'))
            self.assertEqual({f.revision for f in fragments}, {'2023-01-10', '2025-03-01', None})
            self.assertTrue(any('санкционная проверка' in f.text for f in fragments))
            old = next(f for f in fragments if f.revision == '2023-01-10')
            self.assertEqual(old.valid_to, '2025-02-28')
            with self.assertRaises(RetrievalLimitError):
                rag.search('согласование', SearchFilters(), 2)

    def test_similar_companies_are_not_merged_and_filters_do_not_cut_laws(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'base.txt': BASE, 'other.txt': BASE.replace('П-17/2024', 'ПТ-05/2023').replace('Альфа-Трейд', 'Альфа-Трейдинг'),
                         'law.txt': 'Статья 1. Оплата\nОплата по договору обязательна.\n'})
            rag = create_rag(config(tmp))
            filters = SearchFilters(counterparty='Альфа-Трейд')
            fragments = rag.search('договор Оплата', filters)
            self.assertEqual(fragments[0].counterparty, 'ООО «Альфа-Трейд»')
            self.assertTrue(any(f.counterparty is None for f in fragments))
            self.assertTrue(any(f.counterparty == 'ООО «Альфа-Трейдинг»' for f in fragments))
            self.assertEqual(filters, SearchFilters(counterparty='Альфа-Трейд'))

    def test_dense_branch_is_independent_and_never_reembeds_documents_in_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            models = Models()
            cfg = config(tmp, search_mode='hybrid', emb_model='emb', rerank_enabled=True, top_k=40)
            rag = create_rag(cfg, models)
            count = len(models.embed_calls)
            result = rag.search('нетлексическихсовпадений', SearchFilters(), 3)
            self.assertTrue(result)
            self.assertEqual(len(models.embed_calls), count + 1)
            self.assertEqual(models.embed_calls[-1][0], ['нетлексическихсовпадений'])
            self.assertTrue(models.rerank_calls)
            self.assertLessEqual(len(result), 3)
            self.assertTrue(all(c in [chunk.embedding_text for chunk in rag.index.chunks] for c in models.rerank_calls[0][1]))

    def test_fallback_total_failure_and_elapsed_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            models = Models()
            cfg = config(tmp, search_mode='hybrid', emb_model='emb', rerank_enabled=True)
            rag = create_rag(cfg, models)
            with patch.object(models, 'embed', side_effect=ModelUnavailableError('secret')), \
                    patch.object(models, 'rerank', side_effect=RuntimeError('secret')), self.assertLogs('rag.retrieval') as logs:
                fragments = rag.search('адрес', SearchFilters())
            self.assertTrue(fragments)
            self.assertNotIn('secret', ' '.join(logs.output))
            dense = create_rag(replace(cfg, search_mode='dense'), models)
            with patch.object(models, 'embed', side_effect=ModelUnavailableError('secret')), self.assertRaises(RuntimeError):
                dense.search('адрес', SearchFilters())
            with patch.object(rag.retriever._bm25, 'get_scores', side_effect=RuntimeError('private')), self.assertRaises(RuntimeError) as raised:
                rag.search('адрес', SearchFilters())
            self.assertNotIn('private', str(raised.exception))
            self.assertIsInstance(raised.exception.__cause__, RuntimeError)
            def slow(*args):
                time.sleep(.03)
                return [0]
            rag = create_rag(replace(cfg, search_timeout_seconds=.01), models)
            with patch.object(models, 'rerank', side_effect=slow), self.assertRaises(TimeoutError):
                rag.search('адрес', SearchFilters())

    def test_parallel_queries_have_no_request_state_or_filter_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            rag = create_rag(config(tmp))
            before = tuple(rag.index.chunks)
            def run(i):
                return rag.search('адрес' if i % 2 else 'оплачивает', SearchFilters(contract_id='П-17/2024'))
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(run, range(20)))
            self.assertEqual(before, rag.index.chunks)
            self.assertTrue(all(results[i] == results[i % 2] for i in range(20)))

    def test_arguments_rrf_and_range_union(self):
        hits = reciprocal_rank_fusion({'dense': ['b', 'a'], 'bm25': ['a', 'b']})
        self.assertEqual([h.chunk_id for h in hits], ['a', 'b'])
        self.assertAlmostEqual(hits[0].score, 1 / 61 + 1 / 62)
        self.assertEqual(merge_ranges([SourceRange('d', 0, 4), SourceRange('d', 3, 8), SourceRange('other', 0, 4)]),
                         (SourceRange('d', 0, 8), SourceRange('other', 0, 4)))
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp)
            rag = create_rag(config(tmp))
            for query, k in [('', 8), ('  ', 8), (None, 8), ('test', 0), ('test', True), ('test', 1.5)]:
                with self.subTest(query=query, k=k), self.assertRaises(ValueError):
                    rag.search(query, SearchFilters(), k)

    def test_article_references_are_grounded_and_not_recursively_expanded(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus(tmp, {'law112.txt': 'Статья 112. НК РФ\nУникальныйякорь: согласно статье 114 настоящего Кодекса.\n',
                         'law114.txt': 'Статья 114. НК РФ\nПоложение статьи 284 настоящего Кодекса.\n',
                         'law284.txt': 'Статья 284. НК РФ\nСамостоятельное основание.\n',
                         'different-code.txt': 'Статья 114. ТК РФ\nДругой кодекс.\n'})
            rag = create_rag(config(tmp))
            fragments = rag.search('Уникальныйякорь', SearchFilters())
            self.assertEqual({f.title for f in fragments}, {'Статья 112. НК РФ', 'Статья 114. НК РФ'})
