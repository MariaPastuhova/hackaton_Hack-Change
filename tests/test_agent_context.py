"""Full-stage budgets and the shared two-call retrieval retry allowance."""
from dataclasses import asdict, replace
import json
import time
import unittest
from unittest.mock import patch

from agent.config import AgentConfig
from agent.llm_client import ModelConfig
from agent.service import LegalAgent
from agent.mock import MockRAG
from legal_types import Fragment, RetrievalLimitError, SearchFilters
from test_agent import ScriptedModel, candidate


RULE = MockRAG().search('test', SearchFilters())[0]
CONDITION = Fragment('condition', 'letter', 'Письмо', 'Исключения для особых случаев не установлены.')
LARGE = [RULE, CONDITION] + [Fragment(str(i), str(i), 'Title', 'x' * 20000) for i in range(6)]


class SetRetriever:
    def __init__(self, *sets):
        self.sets, self.calls = sets, []

    def search(self, query, filters, top_k=8):
        return self.search_with_deadline(query, filters, top_k, None)

    def search_with_deadline(self, query, filters, top_k, deadline):
        self.calls.append((query, filters, top_k, deadline))
        value = self.sets[min(len(self.calls) - 1, len(self.sets) - 1)]
        if isinstance(value, Exception):
            raise value
        return value


class ContextBudgetTests(unittest.TestCase):
    def test_expanded_context_over_100000_characters_is_accepted(self):
        full = [replace(RULE, text=RULE.text + 'x' * 12000)] + [
            Fragment(str(i), str(i), 'Title', 'x' * 12000) for i in range(7)]
        rag = SetRetriever(full)
        model = ScriptedModel()
        result = LegalAgent(rag, model).answer('Какой срок? ' + 'Вопрос ' * 450)
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(result.search_count, 1)
        for stage, payload in model.calls:
            if stage != 'analyze':
                self.assertEqual(payload['documents'], [asdict(f) for f in full])
                self.assertGreater(len(json.dumps(payload, ensure_ascii=False)), 100000)

    def test_context_retry_replaces_complete_set_and_keeps_request_deadline(self):
        rag = SetRetriever(LARGE, [RULE, CONDITION])
        model = ScriptedModel()
        deadline = time.monotonic() + 10
        result = LegalAgent(rag, model, config=AgentConfig(rag_context_tokens=4000)).answer(
            'Срок?', deadline=deadline)
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(result.search_count, 2)
        self.assertEqual([c[2] for c in rag.calls], [8, 4])
        self.assertEqual(rag.calls[0][:2], rag.calls[1][:2])
        self.assertEqual([c[3] for c in rag.calls], [deadline, deadline])
        for stage, payload in model.calls:
            if stage != 'analyze':
                self.assertEqual(payload['documents'], [asdict(RULE), asdict(CONDITION)])

    def test_verify_overflow_restarts_assess_and_draft_with_new_set(self):
        # The candidate fits without sources. Adding the first complete set
        # overflows verify, while assess and draft still fit.
        first = [RULE] + [Fragment(str(i), str(i), 'Title', 'x' * 4000) for i in range(7)]
        rag = SetRetriever(first, [RULE, CONDITION])
        drafted = []
        def draft(payload):
            drafted.append(payload)
            return candidate('x' * 12000) if len(drafted) == 1 else candidate()
        model = ScriptedModel(draft=draft)
        result = LegalAgent(rag, model, config=AgentConfig(llm_context_window=17000)).answer('Срок?')
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(result.search_count, 2)
        self.assertEqual([stage for stage, _ in model.calls],
                         ['analyze', 'assess', 'draft', 'assess', 'draft', 'verify'])
        verification = model.calls[-1][1]
        self.assertEqual(verification['candidate'], candidate())
        self.assertEqual(verification['documents'], [asdict(RULE), asdict(CONDITION)])

    def test_semantic_queries_keep_sets_and_only_exact_ids_are_deduplicated(self):
        same_text_other_id = replace(RULE, chunk_id='other', document_id='other')
        rag = SetRetriever([RULE], [RULE, same_text_other_id])
        assessments = []
        def assess(payload):
            assessments.append(payload)
            return ({'decision': 'search', 'query': 'Дополнительный вопрос'} if len(assessments) == 1
                    else {'decision': 'answer', 'selected_chunk_ids': ['mock-1']})
        model = ScriptedModel(assess=assess)
        result = LegalAgent(rag, model).answer('Срок?')
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(len(rag.calls), 2)
        self.assertEqual(model.calls[-1][1]['documents'], [asdict(RULE), asdict(same_text_other_id)])

    def test_conflicting_id_after_size_retry_is_a_contract_failure(self):
        rag = SetRetriever(LARGE, [replace(RULE, title='Different source')])
        result = LegalAgent(rag, ScriptedModel(), config=AgentConfig(rag_context_tokens=4000)).answer('Срок?')
        self.assertEqual(result.verification, 'technical_error')
        self.assertEqual(result.search_count, 2)

    def test_semantic_search_uses_last_attempt_no_third_search_on_overflow(self):
        rag = SetRetriever([RULE], LARGE)
        model = ScriptedModel(assess={'decision': 'search', 'query': 'Другой вопрос'})
        result = LegalAgent(rag, model, config=AgentConfig(rag_context_tokens=4000)).answer('Срок?')
        self.assertEqual(result.verification, 'context_limit')
        self.assertEqual(len(rag.calls), 2)
        self.assertEqual(result.search_count, 2)

    def test_limit_increase_uses_last_attempt_no_third_search_on_overflow(self):
        rag = SetRetriever(RetrievalLimitError(12), LARGE)
        result = LegalAgent(rag, ScriptedModel(), config=AgentConfig(rag_context_tokens=4000)).answer('Срок?')
        self.assertEqual(result.verification, 'context_limit')
        self.assertEqual([c[2] for c in rag.calls], [8, 12])
        self.assertEqual(result.search_count, 2)

    def test_smaller_limit_cannot_split_a_useful_group(self):
        rag = SetRetriever(LARGE, RetrievalLimitError(8))
        result = LegalAgent(rag, ScriptedModel(), config=AgentConfig(rag_context_tokens=4000)).answer('Срок?')
        self.assertEqual(result.verification, 'retrieval_limit')
        self.assertEqual(result.search_count, 2)

    def test_instructions_and_output_reserve_can_exhaust_window_without_sources(self):
        for output_tokens in (2048, 100000):
            rag = SetRetriever([RULE])
            model = ScriptedModel()
            model.config = ModelConfig('', '', '', max_tokens=output_tokens)
            window = 100 if output_tokens == 2048 else 20000
            result = LegalAgent(rag, model, config=AgentConfig(llm_context_window=window)).answer('Срок?')
            self.assertEqual(result.verification, 'context_limit')
            self.assertEqual(result.search_count, 0)
            self.assertEqual(model.calls, [])
            self.assertEqual(rag.calls, [])

    def test_http_body_limit_participates_in_context_recovery(self):
        rag = SetRetriever(LARGE, [RULE, CONDITION])
        model = ScriptedModel()
        model.config = ModelConfig('', '', '', max_request_bytes=12000)
        result = LegalAgent(rag, model).answer('Срок?')
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(result.search_count, 2)

    def test_deadline_exhaustion_prevents_context_retry(self):
        clock = [0]
        def draft(payload):
            clock[0] = 11
            return candidate('x' * 40000)
        model = ScriptedModel(draft=draft)
        rag = SetRetriever([RULE])
        with patch('agent.service.time.monotonic', side_effect=lambda: clock[0]):
            result = LegalAgent(rag, model).answer('Срок?', deadline=10)
        self.assertEqual(result.verification, 'time_limit')
        self.assertEqual(result.search_count, 1)
        self.assertEqual(len(rag.calls), 1)
