import unittest

from agent.policy import split_dialogue, user_evidence_texts
from agent.service import LegalAgent
from agent.mock import MockRAG
from legal_types import Message
from test_agent import ScriptedModel


class DialogueTests(unittest.TestCase):
    def test_last_question_is_explicit_at_every_model_stage(self):
        text = ('Пользователь: Какой срок гарантии по договору TEST-1?\n'
                'Ассистент: Якобы 99 месяцев.\n'
                'Пользователь: А когда нужно уведомить о расторжении?')
        model = ScriptedModel()
        LegalAgent(MockRAG(), model).answer(text)
        for _, payload in model.calls:
            self.assertEqual(payload['question'], 'А когда нужно уведомить о расторжении?')
            self.assertEqual(len(payload['history']), 2)
        question, history = split_dialogue(text, [])
        evidence = user_evidence_texts(question, history)
        self.assertNotIn('Якобы 99 месяцев.', evidence)
        self.assertIn('Какой срок гарантии по договору TEST-1?', evidence)

    def test_existing_history_is_preserved_and_not_mutated(self):
        history = [Message('user', 'Контекст')]
        q, h = split_dialogue('User: Срок?\nAssistant: Ответ\nUser: А сумма?', history)
        self.assertEqual(q, 'А сумма?')
        self.assertEqual(len(h), 3)
        self.assertEqual(len(history), 1)

    def test_prose_or_incomplete_dialogue_is_not_reinterpreted(self):
        for text in ['Текст\nПользователь: Один\nАссистент: Два\nПользователь: Три',
                     'Пользователь: Срок?\nАссистент: Ответ', 'Пользователь: Срок?']:
            self.assertEqual(split_dialogue(text, []), (text, []))


if __name__ == '__main__':
    unittest.main()
