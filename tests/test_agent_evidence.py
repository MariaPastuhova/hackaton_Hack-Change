"""Complete evidence must reach generation, verification and repair unchanged."""
from dataclasses import asdict, replace
import unittest

from agent.dates import applicability
from agent.service import LegalAgent
from agent.mock import MockRAG
from legal_types import Fragment, SearchFilters
from test_agent import ScriptedModel, candidate


class EvidenceTests(unittest.TestCase):
    def test_unlinked_exception_reaches_every_stage_and_causes_repair(self):
        rule = MockRAG().search('test', SearchFilters())[0]
        exception = Fragment('exception', 'letter', 'Уточняющее письмо',
                             'Для срочных договоров уведомление направляется за 10 дней.',
                             page=2, start_char=15,
                             end_char=15 + len('Для срочных договоров уведомление направляется за 10 дней.'))
        class RAG:
            def search(self, *args):
                return [rule, exception]
        def verify(payload):
            self.assertEqual(payload['documents'], [asdict(rule), asdict(exception)])
            if '10 дней' not in payload['candidate']['claims'][0]['text']:
                return {'supported': False, 'issues': ['Игнорируется исключение из письма']}
            return {'supported': True, 'issues': []}
        model = ScriptedModel(verify=verify, repair=candidate(
            'Для срочных договоров уведомление направляется за 10 дней.',
            quote=exception.text, source='exception'))
        result = LegalAgent(RAG(), model).answer('Какой срок?')
        self.assertEqual(result.verification, 'passed')
        self.assertIn('10 дней', result.answer)
        self.assertEqual([f.chunk_id for f in result.sources], ['exception'])
        for stage, payload in model.calls:
            if stage != 'analyze':
                self.assertEqual(payload['documents'], [asdict(rule), asdict(exception)])
                self.assertEqual(payload['source_applicability']['exception']['status'], 'unknown')
        self.assertIn('repair', [s for s, _ in model.calls])

    def test_unrelated_contract_stays_in_context_but_cannot_support_claim(self):
        rule = MockRAG().search('test', SearchFilters())[0]
        other = replace(rule, chunk_id='other', document_id='other', contract_id='OTHER-2')
        class RAG:
            def search(self, *args):
                return [rule, other]
        q = 'Договор TEST-1. Какой срок?'
        model = ScriptedModel(analyze={'query': q, 'filters': {'contract_id': 'TEST-1'},
            'filter_evidence': {'contract_id': 'Договор TEST-1'}},
            draft=candidate(source='other'), repair=candidate(source='other'))
        result = LegalAgent(RAG(), model).answer(q)
        self.assertEqual(result.status, 'insufficient_evidence')
        self.assertNotIn('verify', [s for s, _ in model.calls])
        for stage, payload in model.calls:
            if stage != 'analyze':
                self.assertEqual(len(payload['documents']), 2)
                self.assertEqual(payload['source_applicability']['other']['status'], 'not_applicable')

    def test_unknown_validity_is_not_confirmed_as_unlimited(self):
        f = Fragment('a', 'a', 'A', 'Text')
        self.assertEqual(applicability(f, SearchFilters(event_date='2024-01-01'))['status'], 'unknown')
