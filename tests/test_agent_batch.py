import csv
from contextlib import redirect_stderr
from dataclasses import replace
import json
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import URLError

from agent.dates import event_interval, condition_state
from agent.policy import grounded_analysis
from agent.service import LegalAgent
from legal_types import Fragment, AgentResult
from agent.llm_client import ProxyLLM, ModelConfig, DeadlineExceeded
from agent.checkpoints import atomic_replace
from agent.mock import MockRAG
from submission.solution import run_csv, save_answers, TIME_FALLBACK, TECHNICAL_FALLBACK
from scripts.evaluate_agent import load_cases, prepare_manifest, evaluate_case
from test_agent import ScriptedModel, candidate
from test_agent_limits import RecordingRAG
import test_agent_limits as limits


def historical_analysis(value='2024-08', precision='month'):
    evidence = ('Договор заключали в августе 2024 года.' if value == '2024-08'
                else 'Договор подписан в 2025 году.')
    return {'query': 'Одобрение договора', 'filters': {}, 'dates': [],
            'periods': [{'kind': 'contract_signed', 'precision': precision, 'value': value,
                         'evidence': evidence}],
            'validity_event': 'contract_signed', 'validity_evidence': 'Нужно ли было одобрение?'}


class PeriodTests(unittest.TestCase):
    def test_month_preserves_precision_without_invented_exact_date(self):
        q = 'Договор заключали в августе 2024 года. Нужно ли было одобрение?'
        analysis, filters, _ = grounded_analysis(historical_analysis(), q, [q])
        self.assertEqual(filters.dates, ())
        self.assertEqual(filters.event_date, None)
        self.assertEqual(filters.periods[0].precision, 'month')
        self.assertEqual(event_interval(filters, 'contract_signed'), ('2024-08-01', '2024-08-31'))
        self.assertEqual(analysis['validity_event'], 'contract_signed')

    def test_historical_month_selects_old_revision(self):
        q = 'Договор заключали в августе 2024 года. Нужно ли было одобрение?'
        old = Fragment('old', 'reg2023', 'Регламент 2023', 'Одобрение свыше 10 млн.',
            contract_id='REG', revision='2023', valid_from='2023-01-01', valid_to='2025-02-28')
        new = Fragment('new', 'reg2025', 'Регламент 2025', 'Одобрение свыше 15 млн.',
            contract_id='REG', revision='2025', valid_from='2025-03-01')
        model = ScriptedModel(analyze=historical_analysis(),
            assess={'decision': 'answer', 'selected_chunk_ids': ['old', 'new']},
            draft=candidate('Нужно одобрение.', 'Одобрение свыше 10 млн.', 'old'))
        result = LegalAgent(RecordingRAG([old, new]), model).answer(q)
        self.assertEqual(result.status, 'answered')
        self.assertEqual([f.document_id for f in result.sources], ['reg2023'])
        docs = next(p['documents'] for s, p in model.calls if s == 'draft')
        self.assertEqual([f['chunk_id'] for f in docs], ['old', 'new'])
        drafting = next(p for s, p in model.calls if s == 'draft')
        self.assertEqual(drafting['source_applicability']['new']['status'], 'not_applicable')

    def test_year_crossing_revision_change_requires_clarification(self):
        q = 'Договор подписан в 2025 году. Нужно ли было одобрение?'
        old = Fragment('old', 'reg2023', 'Регламент 2023', 'Старое правило',
            contract_id='REG', revision='2023', valid_to='2025-02-28')
        new = Fragment('new', 'reg2025', 'Регламент 2025', 'Новое правило',
            contract_id='REG', revision='2025', valid_from='2025-03-01')
        model = ScriptedModel(analyze=historical_analysis('2025', 'year'),
            assess={'decision': 'answer', 'selected_chunk_ids': ['old']})
        result = LegalAgent(RecordingRAG([old, new]), model).answer(q)
        self.assertEqual(result.status, 'needs_clarification')
        self.assertIn('дата подписания договора', result.answer)

    def test_leap_month(self):
        q = 'Спецификация подписана в феврале 2024 года.'
        _, filters, _ = grounded_analysis({'periods': [{'kind': 'specification_signed',
            'precision': 'month', 'value': '2024-02', 'evidence': q}]}, q, [q])
        self.assertEqual(event_interval(filters, 'specification_signed'), ('2024-02-01', '2024-02-29'))

    def test_period_not_supported_by_user_is_rejected(self):
        q = 'Договор заключали в августе 2024 года.'
        raw = historical_analysis()
        raw['periods'][0]['value'] = '2024-09'
        _, filters, _ = grounded_analysis(raw, q, [q])
        self.assertEqual(filters.periods, ())

    def test_disjoint_periods_are_not_arbitrarily_selected(self):
        a, b = 'Договор подписан в августе 2024 года.', 'Договор подписан в сентябре 2024 года.'
        raw = {'periods': [{'kind': 'contract_signed', 'precision': 'month', 'value': value, 'evidence': text}
                           for value, text in [('2024-08', a), ('2024-09', b)]]}
        _, filters, _ = grounded_analysis(raw, a + ' ' + b, [a + ' ' + b])
        self.assertEqual(filters.periods, ())

    def test_signature_period_alone_does_not_become_validity_date(self):
        q = 'Договор заключали в августе 2024 года.'
        raw = historical_analysis()
        raw.pop('validity_event')
        raw.pop('validity_evidence')
        _, filters, _ = grounded_analysis(raw, q, [q])
        self.assertIsNone(filters.validity_event)

    def test_explicit_range(self):
        q = 'Спецификация подписана между 2024-09-20 и 2024-09-30.'
        _, filters, _ = grounded_analysis({'periods': [{'kind': 'specification_signed',
            'precision': 'range', 'start': '2024-09-20', 'end': '2024-09-30', 'evidence': q}]}, q, [q])
        self.assertEqual(event_interval(filters, 'specification_signed'), ('2024-09-20', '2024-09-30'))

    def test_month_crossing_amendment_boundary_is_unknown(self):
        fixtures = limits.TemporalTests()
        fixtures.setUp()
        q = 'Спецификация подписана в октябре 2024 года.'
        _, filters, _ = grounded_analysis({'periods': [{'kind': 'specification_signed',
            'precision': 'month', 'value': '2024-10', 'evidence': q}]}, q, [q])
        self.assertEqual(condition_state(fixtures.amendment, filters), ('unknown', ['specification_signed']))


class PartialTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = limits.TemporalTests()
        self.fixtures.setUp()

    def mixed_candidate(self):
        draft = candidate('Гарантия 24 месяца.', 'Гарантийный срок составляет 24 месяца.', 'warranty')
        draft['claims'] += candidate('Новый адрес.', 'Доставка осуществляется по новому адресу.', 'amendment')['claims']
        return draft

    def test_confirmed_part_survives_unknown_date(self):
        agent, model, _ = self.fixtures.agent({'filters': {}}, self.mixed_candidate(), ['warranty', 'address'])
        result = agent.answer('Какая гарантия и куда доставка?')
        self.assertEqual(result.status, 'partial')
        self.assertIn('Гарантия 24', result.answer)
        self.assertNotIn('Новый адрес.', result.answer)
        self.assertIn('дата подписания спецификации', result.answer)
        self.assertEqual([f.chunk_id for f in result.sources], ['warranty'])
        verification = next(p for s, p in model.calls if s == 'verify')
        self.assertEqual(len(verification['candidate']['claims']), 1)
        self.assertEqual(verification['candidate']['status'], 'partial')

    def test_assessment_clarification_can_still_yield_partial(self):
        model = ScriptedModel(assess={'decision': 'clarify', 'selected_chunk_ids': ['warranty'],
            'missing_information': ['specification_signed']}, draft=self.mixed_candidate())
        result = LegalAgent(RecordingRAG([self.fixtures.warranty, self.fixtures.address,
                                       self.fixtures.amendment]), model).answer('Гарантия и адрес?')
        self.assertEqual(result.status, 'partial')
        self.assertIn('Гарантия 24', result.answer)

    def test_partial_still_requires_semantic_verification(self):
        agent, model, _ = self.fixtures.agent({'filters': {}}, self.mixed_candidate(), ['warranty'])
        model.overrides['verify'] = {'supported': False, 'issues': ['Не подтверждено']}
        model.overrides['repair'] = self.mixed_candidate()
        result = agent.answer('Гарантия и адрес?')
        self.assertEqual(result.status, 'insufficient_evidence')
        self.assertEqual(result.sources, [])


class BatchTests(unittest.TestCase):
    def paths(self, directory, questions):
        source, target = Path(directory) / 'in.csv', Path(directory) / 'out.csv'
        with source.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id', 'question'])
            writer.writerows(questions)
        return source, target

    def read(self, target):
        with target.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_long_row_does_not_destroy_other_answers(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'x' * 60001), ('2', 'Срок?')])
            with redirect_stderr(io.StringIO()):
                stats = run_csv(LegalAgent(MockRAG(), ScriptedModel()), source, target)
            rows = self.read(target)
            self.assertEqual(rows[0]['answer'], TECHNICAL_FALLBACK)
            self.assertIn('30', rows[1]['answer'])
            self.assertEqual(stats['technical_errors'], 1)
            self.assertEqual(stats['attempted'], 2)

    def test_full_checkpoint_exists_before_first_call(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a'), ('2', 'b')])
            observed = []
            class Agent:
                def answer(self, question, history):
                    with target.open(encoding='utf-8', newline='') as stream:
                        observed.append(list(csv.DictReader(stream)))
                    return AgentResult('answered', 'Готово')
            run_csv(Agent(), source, target)
            self.assertEqual(len(observed[0]), 2)
            self.assertEqual(observed[0][0]['answer'], TIME_FALLBACK)
            self.assertEqual(observed[1][0]['answer'], 'Готово')

    def test_zero_time_budget_preserves_all_ids(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a'), ('2', 'b')])
            stats = run_csv(None, source, target, time_budget_seconds=0)
            self.assertEqual(stats['attempted'], 0)
            self.assertEqual([r['answer'] for r in self.read(target)], [TIME_FALLBACK] * 2)

    def test_budget_exhaustion_stops_starting_new_questions(self):
        clock = [0.0]
        class Agent:
            def answer(self, question, history):
                clock[0] = 11.0
                return AgentResult('answered', 'Готово')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a'), ('2', 'b')])
            with patch('submission.solution.time.monotonic', side_effect=lambda: clock[0]):
                stats = run_csv(Agent(), source, target, time_budget_seconds=10)
            self.assertEqual(stats['attempted'], 1)
            self.assertEqual(self.read(target)[1]['answer'], TIME_FALLBACK)

    def test_invalid_answer_does_not_abort_csv(self):
        class Agent:
            def answer(self, question, history):
                return AgentResult('answered', '' if question == 'a' else 'Ответ')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a'), ('2', 'b')])
            with redirect_stderr(io.StringIO()):
                run_csv(Agent(), source, target)
            self.assertEqual(self.read(target)[1]['answer'], 'Ответ')

    def test_error_logs_do_not_include_raw_exception_text(self):
        class Agent:
            def answer(self, question, history):
                raise RuntimeError('secret-key-do-not-log')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a')])
            logs = io.StringIO()
            with redirect_stderr(logs):
                run_csv(Agent(), source, target)
            self.assertIn('RuntimeError', logs.getvalue())
            self.assertNotIn('secret-key', logs.getvalue())
            self.assertNotIn('secret-key', self.read(target)[0]['answer'])

    def test_interruption_preserves_existing_full_checkpoint(self):
        class Agent:
            def answer(self, question, history):
                if question == 'b':
                    raise KeyboardInterrupt()
                return AgentResult('answered', 'Готово')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source, target = self.paths(directory, [('1', 'a'), ('2', 'b')])
            with self.assertRaises(KeyboardInterrupt):
                run_csv(Agent(), source, target)
            rows = self.read(target)
            self.assertEqual(rows[0]['answer'], 'Готово')
            self.assertEqual(rows[1]['answer'], TIME_FALLBACK)


class DeadlineTests(unittest.TestCase):
    def test_expired_agent_budget_makes_no_model_calls(self):
        model = ScriptedModel()
        result = LegalAgent(MockRAG(), model).answer('Срок?', deadline=time.monotonic() - 1)
        self.assertEqual(result.verification, 'time_limit')
        self.assertEqual(model.calls, [])

    def test_model_timeout_is_limited_by_remaining_budget(self):
        client = ProxyLLM(ModelConfig('http://unused.invalid', 'test', 'test', timeout=45))
        with patch('agent.llm_client.urlopen') as request:
            request.return_value.__enter__.return_value.read.return_value = json.dumps(
                {'choices': [{'message': {'content': '{}'}}]}).encode()
            client.complete_with_deadline('analyze', {}, time.monotonic() + 1)
            self.assertGreater(request.call_args.kwargs['timeout'], 0)
            self.assertLessEqual(request.call_args.kwargs['timeout'], 1)

    def test_retry_does_not_sleep_past_budget(self):
        client = ProxyLLM(ModelConfig('http://unused.invalid', 'test', 'test'))
        with patch('agent.llm_client.urlopen', side_effect=URLError('test')), patch('agent.llm_client.time.sleep') as sleep:
            with self.assertRaises(DeadlineExceeded):
                client.complete_with_deadline('analyze', {}, time.monotonic() + .1)
            sleep.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_preparation_does_not_claim_a_model_run(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            (root / 'knowledge-base').mkdir()
            (root / 'knowledge-base' / 'contract.txt').write_text('1.1. Тестовая норма.', encoding='utf-8')
            (root / 'demo_questions.csv').write_text('id,question\n1,Вопрос?\n', encoding='utf-8')
            suite = {'documents': {'d': {'file': 'contract.txt'}}, 'cases': [
                {'id': 'one', 'demo_id': '1', 'contexts': [{'document': 'd', 'clause': '1.1'}],
                 'review': 'Тестовый ориентир', 'accepted_statuses': ['answered']}]}
            path = root / 'suite.json'
            path.write_text(json.dumps(suite), encoding='utf-8')
            cases = load_cases(root, path)
            manifest = prepare_manifest(cases)
            self.assertEqual(cases[0]['fragments'][0].text, '1.1. Тестовая норма.')
            self.assertEqual(manifest['mode'], 'prepared_not_executed')
            self.assertNotIn('results', manifest)
            self.assertTrue(manifest['manual_review_required'])

    def test_evaluation_keeps_heuristics_separate_from_manual_verdict(self):
        fragments = MockRAG().search('test query', None)
        case = {'id': 'test', 'question': 'Срок?', 'fragments': fragments,
                'accepted_statuses': ['answered'], 'expected_document_ids': ['mock-contract'],
                'review': 'Не golden'}
        result = evaluate_case(case, ScriptedModel())
        self.assertTrue(all(result['heuristic_flags'].values()))
        self.assertIsNone(result['manual_verdict'])
        self.assertEqual(result['logical_model_calls'], 4)


class CheckpointTests(unittest.TestCase):
    def test_save_rejects_missing_answers(self):
        with self.assertRaises(ValueError):
            save_answers([{'id': '1'}], [], 'unused.csv')

    def test_csv_cannot_replace_its_input(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            source = Path(directory) / 'questions.csv'
            original = 'id,question\n1,Вопрос?\n'
            source.write_text(original, encoding='utf-8')
            with self.assertRaises(ValueError):
                run_csv(None, source, source)
            self.assertEqual(source.read_text(encoding='utf-8'), original)

    def test_nonfinite_csv_deadline_is_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run_csv(None, 'unused-in.csv', 'unused-out.csv', deadline=value)

    def test_invalid_model_numbers_are_rejected(self):
        for changes in ({'timeout': float('nan')}, {'timeout': float('inf')},
                        {'temperature': float('nan')}, {'temperature': 3},
                        {'retries': 1.5}, {'max_tokens': True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ProxyLLM(replace(ModelConfig('http://unused.invalid', 'test', 'test'), **changes))

    def test_environment_placeholders_use_fallback(self):
        with patch.dict('os.environ', {'LLM_BASE_URL': 'LLM_BASE_URL', 'BASE_URL': 'http://test/v1',
                'LLM_API_KEY': 'LLM_API_KEY', 'OPENAI_API_KEY': 'test', 'LLM_MODEL': 'test'}, clear=True):
            config = ModelConfig.from_env()
        self.assertEqual(config.base_url, 'http://test/v1')
        self.assertEqual(config.api_key, 'test')

    def test_mock_cannot_write_submission_in_other_case(self):
        from submission.solution import main
        with patch('sys.argv', ['solution.py', '--mock', '--output', 'SUBMISSION.CSV']), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 2)

    def test_transient_file_lock_has_bounded_retries(self):
        with patch('agent.checkpoints.Path.replace', side_effect=[PermissionError(), None]) as replace, patch('agent.checkpoints.time.sleep') as sleep:
            atomic_replace('source', 'target')
        self.assertEqual(replace.call_count, 2)
        self.assertEqual(sleep.call_count, 1)

    def test_permanent_file_lock_is_reported(self):
        with patch('agent.checkpoints.Path.replace', side_effect=PermissionError()) as replace, patch('agent.checkpoints.time.sleep'):
            with self.assertRaises(PermissionError):
                atomic_replace('source', 'target')
        self.assertEqual(replace.call_count, 3)


if __name__ == '__main__':
    unittest.main()
