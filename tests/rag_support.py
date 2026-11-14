"""Small source fixtures and deterministic model doubles for real RAG tests."""
from pathlib import Path

import numpy as np

from rag.config import RagConfig

BASE = ('ДОГОВОР ПОСТАВКИ № П-17/2024\nг. Москва — 12 февраля 2024 г.\n'
        'ООО «Альфа-Трейд» (ИНН 7701234567), Поставщик.\n'
        '1. Общие условия\n1.1. Покупатель оплачивает товар в течение 30 календарных дней.\n'
        '3. Поставка\n3.2. Адрес доставки: Москва, Складская, 4.\n'
        '9. Действие\n9.1. Договор вступает в силу с даты подписания и действует до 31 декабря 2026 г.\n')
AMENDMENT = ('ДОПОЛНИТЕЛЬНОЕ СОГЛАШЕНИЕ № 1\nк договору поставки № П-17/2024 от 12 февраля 2024 г.\n'
             'г. Москва — 3 сентября 2024 г.\nИзложить пункт 3.2 договора в следующей редакции:\n'
             '«3.2. Новый адрес доставки: Химки, Заводская, 15».\n'
             'Новый адрес доставки применяется к партиям, Спецификации на которые подписаны после 1 октября 2024 г.\n'
             'Настоящее дополнительное соглашение вступает в силу с даты подписания.\n')
OLD = ('РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ\nРедакция от 10.01.2023\n'
       '1. Согласование\n1.1. Договор свыше 1 000 000 рублей согласуется с финансовым директором.\n')
NEW = ('РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ\nРедакция от 01.03.2025. Действует с 01.03.2025. '
       'Редакция от 10.01.2023 утрачивает силу.\n'
       '1. Согласование\n1.1. Договор свыше 3 000 000 рублей согласуется с финансовым директором.\n'
       '5. Особые случаи\n5.4. Иностранные контрагенты проходят валютный контроль.\n')
LETTER = ('ПИСЬМО КОМПЛАЕНСА\nС 21 апреля 2025 г. до подписания любого договора с иностранным контрагентом '
          'обязательна санкционная проверка.\nТребование применяется в дополнение к порядку, установленному '
          'п. 5.4 Регламента согласования договоров (ред. от 01.03.2025).\n')


def corpus(root, files=None):
    path = Path(root) / 'knowledge-base'
    path.mkdir(exist_ok=True)
    for name, text in (files or {'base.txt': BASE, 'amendment.txt': AMENDMENT}).items():
        (path / name).write_bytes(text.encode('utf-8'))
    return path


def config(root, **kwargs):
    values = dict(kb_path=Path(root) / 'knowledge-base', index_dir=Path(root) / 'index',
                  search_mode='bm25', rerank_enabled=False)
    values.update(kwargs)
    return RagConfig(**values)


class Models:
    def __init__(self):
        self.embed_calls = []
        self.rerank_calls = []
        self.closed = 0

    def embed(self, texts, deadline):
        self.embed_calls.append((list(texts), deadline))
        return np.array([[len(t) % 11 + 1, t.count('адрес') + 1, t.count('оплат') + 1] for t in texts], dtype=np.float32)

    def rerank(self, query, candidates, top_n, deadline):
        self.rerank_calls.append((query, list(candidates), top_n, deadline))
        return list(reversed(range(len(candidates))))[:top_n]

    def close(self):
        self.closed += 1
