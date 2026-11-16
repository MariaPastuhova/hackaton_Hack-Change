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

## Запуск через Docker

Нужны Docker с Compose и единый OpenAI-совместимый прокси моделей, как в автоматической проверке.
Адрес прокси должен быть доступен из backend-контейнера.
API должен поддерживать `/chat/completions`, `/embeddings` и `/rerank`
(последний используется при `RAG_RERANK_ENABLED=true`). Модели не входят в Compose приложения.

1. Скопируйте `.env.example` в `.env`.
2. Заполните `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL` значениями вашего API.
   Укажите точные `EMB_MODEL` и `RERANKER_MODEL`, если их ID отличаются от примера.
   Для общего прокси оставьте `RAG_BASE_URL` и `RAG_API_KEY` пустыми: поиск использует
   тот же адрес и ключ. Для отдельного сервиса моделей заполните эти два поля.
3. Проверьте наличие `materials/knowledge-base.zip` или укажите другой архив
   в `RAG_KB_HOST_PATH`. Он монтируется в контейнер только для чтения.
4. Запустите из корня репозитория:

```bash
docker compose up -d --build --wait --wait-timeout 1200
```

Приложение доступно на `http://localhost` (порт `APP_PORT`, по умолчанию 80), API — через `/api`.
Проверка готовности backend: `curl --fail http://localhost/api/system/ready`.
Первый запуск строит индекс; последующие используют постоянный том `rag-index`.
Подробности доступны через `docker compose logs backend`.
Готовность индекса не подтверждает успешную генерацию: затем проверьте вопрос в чате.

Не указывайте `127.0.0.1` для внешнего API: внутри backend это сам контейнер.
Используйте имя сервиса в общей Docker-сети либо доступный контейнеру сетевой адрес.
Ключи хранятся только в игнорируемом `.env` и передаются backend при запуске;
фронтенд получает только публичный `VITE_API_URL=/api` при сборке.
Переменные `LLM_*`, `EMB_MODEL`, `RERANKER_MODEL`, `RAG_BASE_URL`, `RAG_API_KEY` можно
также задать в окружении Docker-хоста. Для генерации поддерживаются альтернативные
имена `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` и `GEN_MODEL`.

Для сдачи используется общий прокси: DeepSeek V4.1 Flash, BAAI/bge-m3 и Qwen3 Reranker 8B.
Адрес, ключ и точные ID моделей передаются при развёртывании через `.env` или окружение
Docker-хоста. Образы содержат код и nginx-конфигурацию; исходники с хоста поверх образов
не монтируются. Backend запускается без перезагрузки кода, от непривилегированного
пользователя. Пошаговая проверка API и детали конфигурации: [SERVER_RUN.md](SERVER_RUN.md).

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
