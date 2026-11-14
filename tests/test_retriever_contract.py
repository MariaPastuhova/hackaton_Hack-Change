"""Agent-side checks for retriever contract v1; no live retrieval or model calls."""
from dataclasses import replace
import time
import unittest

from agent.dates import validate_fragment
from agent.service import LegalAgent
from legal_types import Fragment, RetrievalLimitError, SearchFilters
from agent.mock import MockRAG
from test_agent import ScriptedModel


class RetrieverContractTests(unittest.TestCase):
    def test_offsets_are_optional_and_serializable(self):
        f = MockRAG().search('test', SearchFilters())[0]
        validate_fragment(f)
        validate_fragment(replace(f, start_char=10, end_char=10 + len(f.text)))
        self.assertIsNone(f.start_char)

    def test_invalid_offsets_are_rejected(self):
        f = MockRAG().search('test', SearchFilters())[0]
        for lo, hi in [(None, 5), (0, None), (-1, 5), (0, 0), (False, 5),
                       (0, len(f.text) + 1), (1.0, 5)]:
            with self.subTest(lo=lo, hi=hi), self.assertRaises(ValueError):
                validate_fragment(replace(f, start_char=lo, end_char=hi))

    def test_long_original_range_is_not_arbitrarily_cut(self):
        validate_fragment(Fragment('long', 'doc', 'title', 'x' * 21000))

    def test_mock_validates_search_arguments(self):
        for query, k in [('', 8), ('  ', 8), ('test', 0), ('test', True), ('test', 1.5)]:
            with self.subTest(query=query, k=k), self.assertRaises(ValueError):
                MockRAG().search(query, SearchFilters(), k)

    def test_mock_keeps_amendment_group_complete(self):
        rag = MockRAG('amendment')
        with self.assertRaises(RetrievalLimitError) as raised:
            rag.search('test', SearchFilters(), 1)
        self.assertEqual(raised.exception.required_top_k, 2)
        self.assertEqual(len(rag.search('test', SearchFilters(), 2)), 2)

    def test_limit_error_metadata(self):
        self.assertIsNone(RetrievalLimitError().required_top_k)
        for value in [0, -1, True, 1.5]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                RetrievalLimitError(value)

    def test_agent_retries_limit_once_with_same_query_and_filters(self):
        class RAG:
            def __init__(self):
                self.calls = []

            def search(self, query, filters, top_k):
                self.calls.append((query, filters, top_k))
                if top_k < 12:
                    raise RetrievalLimitError(12)
                return MockRAG().search(query, filters, top_k)

        rag = RAG()
        result = LegalAgent(rag, ScriptedModel()).answer('test')
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(result.search_count, 2)
        self.assertEqual([c[2] for c in rag.calls], [8, 12])
        self.assertEqual(rag.calls[0][:2], rag.calls[1][:2])

    def test_unknown_required_limit_uses_bounded_increase(self):
        class RAG:
            calls = 0

            def search(self, query, filters, top_k):
                self.calls += 1
                if self.calls == 1:
                    raise RetrievalLimitError()
                self.limit = top_k
                return MockRAG().search(query, filters, top_k)

        rag = RAG()
        self.assertEqual(LegalAgent(rag, ScriptedModel()).answer('test').verification, 'passed')
        self.assertEqual(rag.limit, 16)

    def test_repeated_or_excessive_limit_is_not_no_evidence(self):
        for required, expected_calls in [(12, 2), (31, 1)]:
            class RAG:
                def search(self, query, filters, top_k):
                    raise RetrievalLimitError(required)
            result = LegalAgent(RAG(), ScriptedModel()).answer('test')
            self.assertEqual(result.verification, 'retrieval_limit')
            self.assertEqual(result.search_count, expected_calls)

    def test_deadline_method_receives_absolute_numeric_deadline(self):
        class RAG:
            def search(self, *args):
                raise AssertionError('Expected deadline-aware search')

            def search_with_deadline(self, query, filters, top_k, deadline):
                self.deadline = deadline
                return MockRAG().search(query, filters, top_k)

        rag = RAG()
        deadline = time.monotonic() + 5
        result = LegalAgent(rag, ScriptedModel()).answer('test', deadline=deadline)
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(rag.deadline, deadline)

    def test_no_deadline_uses_search(self):
        class RAG(MockRAG):
            def search_with_deadline(self, *args):
                raise AssertionError('None is not a contract deadline')
        self.assertEqual(LegalAgent(RAG(), ScriptedModel()).answer('test').verification, 'passed')

    def test_rag_timeout_and_failure_have_distinct_results(self):
        for error, expected in [(TimeoutError('private'), 'time_limit'),
                                (RuntimeError('private'), 'technical_error')]:
            class RAG:
                def search(self, *args):
                    raise error
            result = LegalAgent(RAG(), ScriptedModel()).answer('test')
            self.assertEqual(result.verification, expected)
            self.assertNotIn('private', result.answer)

    def test_mock_expired_deadline(self):
        with self.assertRaises(TimeoutError):
            MockRAG().search_with_deadline('test', SearchFilters(), 8, time.monotonic() - 1)

    def test_duplicate_ids_within_one_response_are_rejected(self):
        class RAG:
            def search(self, *args):
                f = MockRAG().search('test', SearchFilters())[0]
                return [f, f]
        self.assertEqual(LegalAgent(RAG(), ScriptedModel()).answer('test').verification,
                         'technical_error')
