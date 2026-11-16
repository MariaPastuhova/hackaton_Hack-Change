"""Provider options remain opt-in and malformed responses fail safely."""
from dataclasses import replace
import json
import os
import time
from urllib.error import HTTPError
import unittest
from unittest.mock import MagicMock, patch

from agent.llm_client import DeadlineExceeded, ModelConfig, ModelError, ProxyLLM, request_body


class LLMOptionsTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig('http://unused.invalid/v1', 'test', 'test')

    def test_provider_options_are_opt_in_and_false_is_preserved(self):
        body = json.loads(request_body(self.config, 'analyze', {}))
        self.assertNotIn('response_format', body)
        self.assertNotIn('chat_template_kwargs', body)
        env = {'LLM_BASE_URL': self.config.base_url, 'LLM_API_KEY': 'test',
               'LLM_MODEL': 'test', 'LLM_RESPONSE_FORMAT': 'json_object',
               'LLM_ENABLE_THINKING': 'false'}
        with patch.dict(os.environ, env, clear=True):
            config = ModelConfig.from_env()
        client = ProxyLLM(config)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            'choices': [{'message': {'content': '{"query":"test"}'},
                         'finish_reason': 'stop'}]}).encode()
        with patch('agent.llm_client.urlopen', return_value=response) as send:
            self.assertEqual(client.complete('analyze', {}), {'query': 'test'})
        sent = json.loads(send.call_args.args[0].data)
        self.assertEqual(sent['response_format'], {'type': 'json_object'})
        self.assertEqual(sent['chat_template_kwargs'], {'enable_thinking': False})

    def test_invalid_options_fail_before_network(self):
        for changes in ({'response_format': 'xml'}, {'enable_thinking': 'false'},
                        {'min_request_interval': -1}, {'min_request_interval': float('nan')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ProxyLLM(replace(self.config, **changes))
        with patch.dict(os.environ, {'LLM_BASE_URL': self.config.base_url,
                'LLM_API_KEY': 'test', 'LLM_MODEL': 'test',
                'LLM_ENABLE_THINKING': 'maybe'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'LLM_ENABLE_THINKING'):
                ModelConfig.from_env()

    def test_rate_limit_wait_respects_question_deadline(self):
        client = ProxyLLM(replace(self.config, min_request_interval=2))
        client._next_request_at = time.monotonic() + 5
        with patch('agent.llm_client.urlopen') as send, \
                patch('agent.llm_client.time.sleep') as sleep:
            with self.assertRaises(DeadlineExceeded):
                client.complete_with_deadline('analyze', {}, time.monotonic() + 1)
            send.assert_not_called()
            sleep.assert_not_called()

    def test_429_honors_retry_after_and_does_not_exceed_deadline(self):
        error = HTTPError(self.config.base_url, 429, 'rate limit', {'Retry-After': '20'}, None)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
        with patch('agent.llm_client.urlopen', side_effect=[error, response]), \
                patch('agent.llm_client.time.sleep') as sleep:
            self.assertEqual(ProxyLLM(self.config).complete('analyze', {}), {})
            sleep.assert_called_once_with(20)
        with patch('agent.llm_client.urlopen', side_effect=error), \
                patch('agent.llm_client.time.sleep') as sleep:
            with self.assertRaises(DeadlineExceeded):
                ProxyLLM(self.config).complete_with_deadline('analyze', {}, time.monotonic() + 1)
            sleep.assert_not_called()

    def test_truncated_and_empty_content_are_not_accepted(self):
        for content, finish in [('{"ok":true}', 'length'), (None, 'stop')]:
            response = MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps({
                'choices': [{'message': {'content': content},
                             'finish_reason': finish}]}).encode()
            with self.subTest(content=content, finish=finish), \
                    patch('agent.llm_client.urlopen', return_value=response):
                with self.assertRaises(ModelError):
                    ProxyLLM(self.config).complete('analyze', {})
