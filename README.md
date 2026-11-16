# hack_and_change

Прототип юридического ассистента: поиск оснований в базе знаний, формирование ответа
со ссылками и проверка подтверждающих фрагментов.

Актуальный архив для загрузки на платформу: **[submission.zip](submission.zip)**.
Он содержит доработанный агент и RAG. Учебный `materials/sample_submission.zip`
удалён, чтобы не перепутать его с решением команды.

| Каталог или файл | Компонент |
|---|---|
| backend/ | HTTP-приложение и инфраструктура |
| frontend/ | Веб-интерфейс |
| nginx/ | Конфигурация проксирования |
| backend/agent/service.py | Логика агента |
| backend/rag/ | Индекс, гибридный поиск и связанные основания |
| scripts/rag_cli.py | Подготовка индекса и отладочный поиск |
| scripts/build_submission.py | Экспорт плоского ZIP для платформы |
| submission/solution.py | CSV-обработчик платформы |
| tests/fixtures/evaluation/ | Набор проверки модели |

## Документация

- [Агент и запуск](AGENT_README.md)
- [RAG: настройка, поиск и экспорт](RAG_README.md)
- [Интеграция и выпуск](TEAM_HANDOFF.md)
- [План разработки](DEVELOPMENT_PLAN.md)
- [Оценка модели](tests/fixtures/evaluation/README.md)
- [Frontend](frontend/README.md)

## Проверки агента

~~~bash
PYTHONPATH=.:backend python3 -m unittest discover -s tests -v
PYTHONPATH=.:backend python3 -m scripts.evaluate_agent --prepare-only
~~~

Автоматические тесты используют тестовые зависимости. Подключение реального поиска
и прокси, веб-интеграция и полный серверный прогон проверяются отдельно.

Python-команды выполняются из корня с `PYTHONPATH=.:backend`.
CLI: `PYTHONPATH=.:backend python3 -m submission.solution --help`.
RAG реализован в `backend/rag`. Сборка платформенного ZIP:
`python3 -m scripts.build_submission --output dist/submission.zip`.
Требования к Docker после переноса перечислены в [SERVER_RUN.md](SERVER_RUN.md).

## Веб-интерфейс

Рабочее место юриста: независимые диалоги, уточнение обстоятельств, ответы с
цитатами и просмотр исходных документов. При настроенном серверном `.env`:

```bash
docker compose up --build
```

Интерфейс доступен на http://localhost; nginx направляет `/api` в backend.
Для локальной разработки фронта: `cd frontend`, `npm ci`, `npm run dev`;
backend запускается отдельно на порту 8000. Полный порядок запуска, подключённые
API и ограничения описаны в [frontend/README.md](frontend/README.md).
