"""HTTP route against the existing application; optional backend dependencies."""
import unittest

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from legal_types import AgentResult


@unittest.skipUnless(TestClient, 'Backend HTTP dependencies are not installed')
class ChatAdapterTests(unittest.TestCase):
    def test_existing_app_reuses_ready_agent_and_passes_explicit_history(self):
        from presentations.app import create_app
        calls = []
        class Agent:
            def answer(self, question, history):
                calls.append((question, history))
                return AgentResult('answered', 'Проверено')
        agent = Agent()
        app = create_app(agent=agent)
        with TestClient(app) as client:
            for _ in range(2):
                response = client.post('/chat', json={'question': 'Срок?',
                    'history': [{'role': 'user', 'content': 'Договор TEST-1'}]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['answer'], 'Проверено')
            self.assertEqual(client.get('/system/health').status_code, 200)
        self.assertIs(app.state.agent, agent)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1][0].role, 'user')

    def test_missing_agent_is_unavailable(self):
        from presentations.app import create_app
        with TestClient(create_app()) as client:
            self.assertEqual(client.post('/chat', json={'question': 'Срок?'}).status_code, 503)
