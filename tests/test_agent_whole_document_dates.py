from dataclasses import replace
import unittest

from agent.dates import citation_affects_clauses
from agent.service import LegalAgent
from legal_types import Fragment
from test_agent import ScriptedModel, candidate
import test_agent_limits as limits


class WholeDocumentDatesTests(unittest.TestCase):
    def setUp(self):
        fixture = limits.TemporalTests();fixture.setUp()
        self.amendment = fixture.amendment
        self.whole = Fragment('whole','contract','Договор',
            '3.2. Доставка осуществляется по старому адресу.\n'
            '3.3. Датой поставки считается дата УПД.\n'
            '5.2. Гарантийный срок составляет 24 месяца.',contract_id='TEST-1')

    def test_quote_scope_distinguishes_address_and_unaffected_warranty(self):
        self.assertTrue(citation_affects_clauses(self.whole,'Доставка осуществляется по старому адресу.',('3.2',)))
        self.assertFalse(citation_affects_clauses(self.whole,'Гарантийный срок составляет 24 месяца.',('3.2',)))

    def test_whitespace_normalized_multi_clause_quote_is_still_affected(self):
        self.assertTrue(citation_affects_clauses(self.whole,
            'по старому адресу. 3.3. Датой поставки считается дата УПД.',('3.2',)))

    def test_parent_section_does_not_hide_affected_child_clause(self):
        parent = replace(self.whole,clause='3')
        self.assertTrue(citation_affects_clauses(parent,'Доставка осуществляется по старому адресу.',('3.2',)))
        self.assertFalse(citation_affects_clauses(parent,'Датой поставки считается дата УПД.',('3.2',)))

    def test_whole_document_address_cannot_bypass_missing_specification_date(self):
        model = ScriptedModel(analyze={'filters':{}},assess={'decision':'answer','selected_chunk_ids':['whole']},
            draft=candidate('Старый адрес.','Доставка осуществляется по старому адресу.','whole'),
            verify={'supported':True,'relevant':True,'complete':True,'issues':[],
                    'required_missing_information':[]})
        class RAG:
            def search(inner,*args):return [self.whole,self.amendment]
        result = LegalAgent(RAG(),model).answer('Куда доставка?')
        self.assertEqual(result.status,'needs_clarification')
        self.assertNotIn('verify',[s for s,_ in model.calls])

    def test_whole_document_warranty_stays_answerable_without_address_date(self):
        model = ScriptedModel(analyze={'filters':{}},assess={'decision':'answer','selected_chunk_ids':['whole']},
            draft=candidate('Гарантия 24 месяца.','Гарантийный срок составляет 24 месяца.','whole'))
        class RAG:
            def search(inner,*args):return [self.whole,self.amendment]
        self.assertEqual(LegalAgent(RAG(),model).answer('Какая гарантия?').status,'answered')

    def test_compound_claim_can_be_split_once_to_preserve_unaffected_part(self):
        mixed = candidate('Гарантия 24 месяца, доставка по старому адресу.',
                          'Гарантийный срок составляет 24 месяца.','whole')
        mixed['claims'][0]['citations'].append({'chunk_id':'whole',
                          'quote':'Доставка осуществляется по старому адресу.'})
        repaired = candidate('Гарантия 24 месяца.','Гарантийный срок составляет 24 месяца.','whole')
        repaired['status']='partial';repaired['missing_information']=['specification_signed']
        model = ScriptedModel(analyze={'filters':{}},assess={'decision':'answer','selected_chunk_ids':['whole']},
                              draft=mixed,repair=repaired)
        class RAG:
            def search(inner,*args):return [self.whole,self.amendment]
        result = LegalAgent(RAG(),model).answer('Какая гарантия и адрес?')
        self.assertEqual(result.status,'partial')
        self.assertIn('Гарантия 24',result.answer)
        self.assertIn('дата подписания спецификации',result.answer)
        self.assertEqual(sum(s=='repair' for s,_ in model.calls),1)


if __name__ == '__main__':
    unittest.main()
