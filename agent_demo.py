"""Local console adapter; requires proxy credentials, uses synthetic RAG."""
import json
from agent_factory import create_agent
from legal_types import Message


def main():
    agent = create_agent(allow_mock=True)
    history = []
    print('ТЕСТОВЫЕ документы. /exit — выход; /reset — очистить историю.')
    while True:
        question = input('Вы: ').strip()
        if question == '/exit':
            break
        if question == '/reset':
            history.clear()
            continue
        if not question:
            continue
        result = agent.answer(question, history)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        history.extend([Message('user', question), Message('assistant', result.answer)])


if __name__ == '__main__':
    main()
