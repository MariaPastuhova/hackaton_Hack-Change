"""Evaluation instrumentation must preserve behavior and snapshot mutable data."""
import unittest

from agent.llm_client import ModelError
from scripts.evaluate_agent import CountingModel
from scripts.quality_eval import content_check
from legal_types import AgentResult


class QualityEvaluationTests(unittest.TestCase):
    def test_trace_snapshots_without_mutating_input_or_return_value(self):
        output = {'claims': [{'text': 'ok'}]}
        class Model:
            def complete(self, stage, payload):
                return output
        traced = CountingModel(Model())
        payload = {'documents': [{'text': 'original'}]}
        result = traced.complete_with_deadline('draft', payload, None)
        self.assertIs(result, output)
        payload['documents'][0]['text'] = 'changed'
        result['claims'][0]['text'] = 'changed'
        self.assertEqual(traced.trace[0]['input']['documents'][0]['text'], 'original')
        self.assertEqual(traced.trace[0]['output']['claims'][0]['text'], 'ok')

    def test_trace_does_not_record_arbitrary_exception_text(self):
        class Model:
            def complete(self, *args):
                raise RuntimeError('private provider body')
        traced = CountingModel(Model())
        with self.assertRaises(RuntimeError):
            traced.complete_with_deadline('draft', {}, None)
        self.assertNotIn('private provider body', repr(traced.trace))
        self.assertEqual(traced.trace[0]['error']['error_class'], 'RuntimeError')

    def test_content_check_is_not_a_success_for_a_technical_refusal(self):
        check = {'units': {'period': '30'}}
        result = AgentResult('insufficient_evidence', 'Не найден срок 30 дней')
        self.assertFalse(content_check(result, check)['pass'])


if __name__ == '__main__':
    unittest.main()
