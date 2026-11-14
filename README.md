# hack_and_change

Прототип юридического ассистента: поиск оснований в базе знаний, формирование ответа
со ссылками и проверка подтверждающих фрагментов.

| Каталог или файл | Компонент |
|---|---|
| backend/ | HTTP-приложение и инфраструктура |
| frontend/ | Веб-интерфейс |
| nginx/ | Конфигурация проксирования |
| backend/agent/service.py | Логика агента |
| submission/solution.py | CSV-обработчик платформы |
| tests/fixtures/evaluation/ | Набор проверки модели |

## Документация

- [Агент и запуск](AGENT_README.md)
- [Интеграция и выпуск](TEAM_HANDOFF.md)
- [План разработки](DEVELOPMENT_PLAN.md)
- [Оценка модели](tests/fixtures/evaluation/README.md)
- [Frontend](frontend/README.md)

## Проверки агента

~~~powershell
PYTHONPATH=.:backend python3 -m unittest discover -s tests -v
PYTHONPATH=.:backend python3 -m scripts.evaluate_agent --prepare-only
~~~

Автоматические тесты используют тестовые зависимости. Подключение реального поиска
и прокси, веб-интеграция и полный серверный прогон проверяются отдельно.

Python-команды выполняются из корня с `PYTHONPATH=.:backend`.
CLI: `PYTHONPATH=.:backend python3 -m submission.solution --help`.
RAG разрабатывается отдельно в `backend/rag`; готовой реализации пока нет.
Сборщик платформенного ZIP ещё не реализован: ZIP репозитория не является сабмитом.
Требования к Docker после переноса перечислены в [SERVER_RUN.md](SERVER_RUN.md).
