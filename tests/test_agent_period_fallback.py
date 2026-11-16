import unittest

from agent.policy import grounded_analysis
from agent.dates import event_interval


class PeriodFallbackTests(unittest.TestCase):
    def analyze(self, question, raw=None):
        return grounded_analysis(raw or {'dates': [], 'periods': []}, question, [question])

    def test_omitted_month_is_recovered_with_historical_event(self):
        q = 'Договор заключали в июле 2022 года. Требовалось ли одобрение тогда?'
        analysis, filters, _ = self.analyze(q)
        self.assertEqual(event_interval(filters, 'contract_signed'), ('2022-07-01','2022-07-31'))
        self.assertEqual(filters.dates, ())
        self.assertEqual(filters.validity_event, 'contract_signed')
        self.assertEqual(analysis['answer_scope'], 'historical')

    def test_signature_alone_does_not_assign_historical_applicability(self):
        analysis, filters, _ = self.analyze('Договор подписан в феврале 2024 года. Какой срок поставки записан?')
        self.assertEqual(event_interval(filters, 'contract_signed'), ('2024-02-01','2024-02-29'))
        self.assertIsNone(filters.validity_event)
        self.assertEqual(analysis['answer_scope'], 'document_content')

    def test_year_can_cross_revision_boundary_without_inventing_day(self):
        _, filters, _ = self.analyze('Договор подписан в 2025 году. Нужно ли было одобрение?')
        self.assertEqual(event_interval(filters, 'contract_signed'), ('2025-01-01','2025-12-31'))

    def test_two_event_kinds_or_two_months_are_not_arbitrarily_chosen(self):
        for q in ['Договор и спецификация подписаны в марте 2024 года.',
                  'Договор подписан в марте 2024 года. Договор подписан в апреле 2024 года.']:
            _, filters, _ = self.analyze(q)
            self.assertEqual(filters.periods, ())

    def test_invalid_model_period_is_not_replaced_by_fallback(self):
        q = 'Договор подписан в июле 2024 года.'
        _, filters, _ = self.analyze(q, {'periods':[{'kind':'contract_signed','precision':'month','value':'2024-08','evidence':q}]})
        self.assertEqual(filters.periods, ())

    def test_explicit_day_is_not_downgraded_to_month(self):
        _, filters, _ = self.analyze('Договор подписан 10 июля 2024 года.')
        self.assertEqual(filters.periods, ())

    def test_historical_question_without_event_date_keeps_uncertainty(self):
        analysis, filters, _ = self.analyze('Нужно ли было одобрение на тот момент?')
        self.assertIsNone(filters.validity_event)
        self.assertEqual(analysis['answer_scope'], 'unspecified_date')

    def test_fallback_does_not_turn_negation_or_date_bound_into_event_month(self):
        for q in ['Договор не подписан в июле 2024 года.',
                  'Договор подписан до июля 2024 года.',
                  'Подписан ли договор в июле 2024 года?',
                  'Поставка в июле 2024 года не состоялась.']:
            _, filters, _ = self.analyze(q)
            self.assertEqual(filters.periods, ())


if __name__ == '__main__':
    unittest.main()
