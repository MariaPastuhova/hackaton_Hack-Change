import unittest

from agent.policy import grounded_analysis


class AnalysisShapeTests(unittest.TestCase):
    def test_singleton_evidence_preserves_exact_user_company(self):
        q = '«Бета-Снабжение», какая гарантия?'
        raw = {'search_query':'Бета-Снабжение гарантия',
               'filters':{'counterparty':'Бета-Снабжение'},
               'filter_evidence':[{'counterparty':'Бета-Снабжение'}]}
        analysis, filters, _ = grounded_analysis(raw,q,[q])
        self.assertEqual(filters.counterparty,'Бета-Снабжение')
        self.assertEqual(analysis['query'],'Бета-Снабжение гарантия')

    def test_singleton_shape_does_not_allow_invented_company(self):
        q = '«Бета-Снабжение», какая гарантия?'
        raw = {'filters':{'counterparty':'Бета-Снаб'},
               'filter_evidence':[{'counterparty':'Бета-Снабжение'}]}
        _, filters, _ = grounded_analysis(raw,q,[q])
        self.assertIsNone(filters.counterparty)

    def test_multiple_evidence_objects_are_not_arbitrarily_merged(self):
        q = 'ООО «Бета» и ООО «Гамма»'
        raw = {'filters':{'counterparty':'ООО «Бета»'},
               'filter_evidence':[{'counterparty':'ООО «Бета»'},{'counterparty':'ООО «Гамма»'}]}
        _, filters, _ = grounded_analysis(raw,q,[q])
        self.assertIsNone(filters.counterparty)

    def test_quote_glyphs_in_user_company_evidence_do_not_lose_filter(self):
        q = '«Бета-Снабжение», какая гарантия?'
        raw = {'filters':{'counterparty':'Бета-Снабжение'},
               'filter_evidence':{'counterparty':'"Бета-Снабжение"'}}
        _, filters, _ = grounded_analysis(raw,q,[q])
        self.assertEqual(filters.counterparty,'Бета-Снабжение')

    def test_quote_normalization_cannot_invent_legal_form(self):
        q = 'АО «Бета»'
        raw = {'filters':{'counterparty':'ООО «Бета»'},
               'filter_evidence':{'counterparty':'ООО "Бета"'}}
        _, filters, _ = grounded_analysis(raw,q,[q])
        self.assertIsNone(filters.counterparty)


if __name__ == '__main__':
    unittest.main()
