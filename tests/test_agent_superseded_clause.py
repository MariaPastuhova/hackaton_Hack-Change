import unittest

from test_agent import candidate
import test_agent_limits as limits


class SupersededClauseTests(unittest.TestCase):
    def setUp(self):
        self.fixture=limits.TemporalTests();self.fixture.setUp()

    def test_known_applicable_amendment_blocks_old_clause_even_if_model_supports_it(self):
        q='Спецификация подписана 2024-10-02. Куда доставка?'
        old=candidate('Старый адрес.','Доставка осуществляется по старому адресу.','address')
        agent,model,_=self.fixture.agent(limits.date_analysis('specification_signed','2024-10-02',q),old)
        model.overrides['repair']=old
        result=agent.answer(q)
        self.assertEqual(result.status,'insufficient_evidence')
        self.assertNotIn('verify',[s for s,_ in model.calls])

    def test_known_amendment_does_not_invalidate_unaffected_warranty(self):
        q='Спецификация подписана 2024-10-02. Какая гарантия?'
        warranty=candidate('Гарантия 24 месяца.','Гарантийный срок составляет 24 месяца.','warranty')
        agent,_,_=self.fixture.agent(limits.date_analysis('specification_signed','2024-10-02',q),warranty,['warranty'])
        self.assertEqual(agent.answer(q).status,'answered')

    def test_old_clause_is_available_before_condition_boundary(self):
        q='Спецификация подписана 2024-09-30. Куда доставка?'
        old=candidate('Старый адрес.','Доставка осуществляется по старому адресу.','address')
        agent,_,_=self.fixture.agent(limits.date_analysis('specification_signed','2024-09-30',q),old)
        self.assertEqual(agent.answer(q).status,'answered')


if __name__ == '__main__':
    unittest.main()
