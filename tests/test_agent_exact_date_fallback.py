import unittest
from agent.policy import grounded_analysis
from agent.dates import event_interval


class ExactDateFallbackTests(unittest.TestCase):
    def test_omitted_exact_signature_dates_are_recovered_without_changing_event_kind(self):
        for token in ['2 октября 2024 года','02.10.2024','2024-10-02']:
            q = f'Спецификация подписана {token}. Куда доставка?'
            _,filters,_ = grounded_analysis({'dates':[],'periods':[]},q,[q])
            self.assertEqual(event_interval(filters,'specification_signed'),('2024-10-02','2024-10-02'))
            self.assertIsNone(filters.event_date)
            self.assertIsNone(filters.validity_event)

    def test_bound_or_negated_date_is_not_recovered_as_exact_event(self):
        for q in ['Спецификация не подписана 2 октября 2024 года.',
                  'Спецификация подписана после 2 октября 2024 года.',
                  'Спецификация подписана 30 февраля 2024 года.']:
            _,filters,_ = grounded_analysis({},q,[q])
            self.assertEqual(filters.dates,())

    def test_two_events_in_one_sentence_are_not_guessed(self):
        q = 'Договор подписан 2024-09-30, поставка состоялась 2024-10-02.'
        _,filters,_ = grounded_analysis({},q,[q])
        self.assertEqual(filters.dates,())
