import unittest

from agent.service import LegalAgent
from agent.mock import MockRAG
from test_agent import ScriptedModel, candidate
import test_agent_batch as batch_tests


class VerificationScopeTests(unittest.TestCase):
    def test_supported_but_irrelevant_answer_requires_repair(self):
        replies = iter([{'supported':True,'relevant':False,'issues':[]},
                        {'supported':True,'relevant':True,'issues':[]}])
        model = ScriptedModel(verify=lambda _: next(replies))
        result = LegalAgent(MockRAG(),model).answer('Какой срок уведомления?')
        self.assertEqual(result.verification, 'passed')
        self.assertEqual(sum(s=='repair' for s,_ in model.calls), 1)
        self.assertNotIn('assessment',next(p for s,p in model.calls if s=='verify'))

    def test_persistently_irrelevant_answer_is_rejected(self):
        model = ScriptedModel(verify={'supported':True,'relevant':False,'issues':[]})
        self.assertEqual(LegalAgent(MockRAG(),model).answer('Срок?').status,'insufficient_evidence')

    def test_independent_verifier_can_remove_unnecessary_model_clarification(self):
        model = ScriptedModel(assess={'decision':'partial','selected_chunk_ids':['mock-1'],
                                     'missing_information':['contract_signed']},
            verify={'supported':True,'relevant':True,'complete':True,'issues':[],
                    'required_missing_information':[]})
        result = LegalAgent(MockRAG(),model).answer('Какой срок уведомления записан в договоре?')
        self.assertEqual(result.status,'answered')
        self.assertEqual(result.missing_information,[])

    def test_verifier_cannot_waive_deterministic_amendment_condition(self):
        fixture = batch_tests.PartialTests();fixture.setUp()
        agent, model, _ = fixture.fixtures.agent({'filters':{}}, fixture.mixed_candidate(), ['warranty','address'])
        model.overrides['verify'] = {'supported':True,'relevant':True,'complete':True,
                                    'issues':[],'required_missing_information':[]}
        result = agent.answer('Какая гарантия и куда доставка?')
        self.assertEqual(result.status,'partial')
        self.assertIn('дата подписания спецификации',result.answer)
        self.assertNotIn('Новый адрес.',result.answer)

    def test_unknown_verifier_missing_code_cannot_enter_answer(self):
        model = ScriptedModel(verify={'supported':True,'relevant':True,'issues':[],
                                     'required_missing_information':['invented']})
        result = LegalAgent(MockRAG(),model).answer('Какой срок?')
        self.assertEqual(result.status,'insufficient_evidence')

    def test_supported_incomplete_answer_is_labelled_partial(self):
        model = ScriptedModel(verify={'supported':True,'relevant':True,'complete':False,
                                     'issues':[],'required_missing_information':[]})
        result = LegalAgent(MockRAG(),model).answer('Срок и остальные условия?')
        self.assertEqual(result.status,'partial')
        self.assertEqual(result.verification,'passed')


if __name__ == '__main__':
    unittest.main()
