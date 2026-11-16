import copy
import unittest

from agent.citations import citation_options, resolve_citations
from agent.mock import MockRAG
from agent.service import LegalAgent, validate_candidate
from legal_types import Fragment
from test_agent import ScriptedModel, candidate


class CitationAnchorTests(unittest.TestCase):
    def test_selected_quote_preserves_original_punctuation_and_source(self):
        text = '1. Срок — 3 (трёх) рабочих дня.\n2. Исключения не установлены.'
        options = citation_options([{'chunk_id':'source','text':text}])
        original = {'status':'answered','claims':[{'text':'Срок три дня.',
                    'citations':[{'quote_id':'q1'}]}]}
        snapshot = copy.deepcopy(original)
        result = resolve_citations(original,options)
        self.assertEqual(result['claims'][0]['citations'][0]['quote'],text.splitlines()[0])
        self.assertEqual(validate_candidate(result,[Fragment('source','d','D',text)]),[])
        self.assertEqual(original,snapshot)

    def test_unknown_or_cross_source_anchor_fails_even_with_valid_free_text(self):
        options = citation_options([{'chunk_id':'a','text':'Первый исходный абзац документа.'}])
        for ref in [{'quote_id':'q999','chunk_id':'a','quote':options[0]['quote']},
                    {'quote_id':'q1','chunk_id':'b'}, {'quote_id':[]}]:
            result = resolve_citations({'status':'answered','claims':[{'text':'Ответ','citations':[ref]}]},options)
            self.assertTrue(validate_candidate(result,[Fragment('a','d','D',options[0]['quote'])]))

    def test_catalog_limit_does_not_change_original_document(self):
        doc = {'chunk_id':'a','text':'Обычный исходный абзац.\nДругой исходный абзац.'}
        snapshot = dict(doc)
        self.assertEqual(len(citation_options([doc],max_options=1)),1)
        self.assertEqual(doc,snapshot)

    def test_anchor_is_expanded_before_semantic_verification(self):
        def draft(payload):
            options = payload['citation_options']
            return {'status':'answered','claims':[{'text':'Срок 30 дней.',
                    'citations':[{'quote_id':options[0]['quote_id']}]}]}
        model = ScriptedModel(draft=draft)
        result = LegalAgent(MockRAG(),model).answer('Срок?')
        self.assertEqual(result.verification,'passed')
        verify = next(p for s,p in model.calls if s=='verify')
        self.assertIn('quote',verify['candidate']['claims'][0]['citations'][0])
        self.assertNotIn('quote_id',verify['candidate']['claims'][0]['citations'][0])

    def test_valid_quote_does_not_bypass_semantic_rejection(self):
        def draft(payload):
            return {'status':'answered','claims':[{'text':'Срок 999 дней.',
                    'citations':[{'quote_id':payload['citation_options'][0]['quote_id']}]}]}
        model = ScriptedModel(draft=draft,repair=draft,
                              verify={'supported':False,'issues':['Неверный срок']})
        self.assertEqual(LegalAgent(MockRAG(),model).answer('Срок?').status,'insufficient_evidence')


if __name__ == '__main__':
    unittest.main()
