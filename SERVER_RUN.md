# Подготовка серверного запуска

## Подключение поиска

submission/solution.py по умолчанию загружает create_retriever из корневого rag_retriever.py.
Переменная RETRIEVER_FACTORY позволяет задать другое module:function, включая
rag.factory:create_retriever при пакетном запуске. Если платформа
не разрешает пользовательские переменные, использовать имя по умолчанию.

Сигнатура фабрики: create_retriever(*, data_dir, deadline).
data_dir — pathlib.Path с файлами платформы; deadline — абсолютное значение
time.monotonic() текущего процесса. Фабрика создаёт индекс один раз и возвращает
Retriever с существующим контрактом search. Контракт Retriever v1 не меняется.

preflight вызывает общий лёгкий rag.config.resolve_kb_path(data_dir, explicit_path).
Он должен быть реализован владельцем RAG вместе с фабрикой; агент не дублирует resolver.
Непустой RAG_KB_PATH приоритетнее DATA_DIR, относительный путь считается от cwd.
Неверный явный путь не заменяется запасным архивом. Без RAG_KB_PATH resolver ищет
knowledge-base.zip, kb.zip, knowledge_base.zip, затем распакованную knowledge-base/.
Явно переданный data_dir приоритетнее DATA_DIR. При экспорте импорт rag.config
переписывается на корневой rag_config. До появления этого модуля --check не готов
для реального запуска; агентские тесты используют контрактную имитацию resolver.
При чтении архива не извлекать непроверенные пути. Индексация и сетевые клиенты
должны соблюдать оставшееся время. Импорт фабрики не должен вызывать API или
строить индекс. До подключения настоящего Retriever запуск завершается ошибкой;
автоматической подмены поиска моком нет.

## Проверки

```bash
PYTHONPATH=.:backend python3 -m unittest discover -s tests -q
```

Тест отдельного процесса использует HTTP-имитацию прокси с подготовленными
ответами и тестовый поиск. Он проверяет транспорт и CSV, а не качество модели.

В серверном окружении с предоставленными настройками:

```bash
PYTHONPATH=.:backend RETRIEVER_FACTORY=rag.factory:create_retriever python3 -m submission.solution --check
PYTHONPATH=.:backend RETRIEVER_FACTORY=rag.factory:create_retriever python3 -m submission.solution
```

--check проверяет конфигурацию клиента и AgentConfig (AGENT_RETRIEVAL_TOP_K: 8,
диапазон 1–30), наличие вопросов и базы и импорт
фабрики. Индекс не строится; модель не вызывается; submission.csv не создаётся.
Проверка не подтверждает содержимое базы, доступность API или качество поиска.
TOP_K=40 — внутренний лимит кандидатов RAG; агент его не использует.
Прокси доступен только на платформе. Локальные реквизиты не предоставляются.

## Состав ZIP и Docker

После переноса исходники находятся в backend/agent, submission и scripts.
Сборщик scripts/build_submission.py пока не реализован; простой ZIP репозитория
не является платформенным артефактом. До первого сабмита нужен экспорт по явной
карте модулей с переписыванием импортов через AST. Например:
agent/service.py → legal_agent.py, agent/policy.py → agent_policy.py,
agent/dates.py → agent_dates.py, agent/config.py → agent_config.py,
agent/context.py → agent_context.py,
agent/llm_client.py → llm_client.py, agent/factory.py → agent_factory.py,
agent/checkpoints.py → agent_io.py, rag/factory.py → rag_retriever.py.
Общий legal_types.py копируется из единственного исходника; solution.py и
requirements.txt — из submission/. Экспортированные файлы не редактируются.
Боевой артефакт не требует agent/mock.py: мок загружается только в локальном режиме.

Не включать .env, тестовые фабрики, tests, frontend, входную базу, вопросы и отчёты.
Проверить артефакт из чистого каталога без исходного backend на PYTHONPATH.
submission/requirements.txt содержит разрешённые версии HTTP-зависимостей;
ядро и CSV используют стандартную библиотеку. Зависимости RAG сверить отдельно;
backend/requirements.txt целиком в сабмит не копировать.

Backend собирается из корня репозитория по backend/Dockerfile. В /app копируются
backend/requirements.txt, содержимое backend/ и общий корневой legal_types.py.
В dev-режиме сохраняется bind-mount ./backend:/app и добавлен отдельный readonly
mount ./legal_types.py:/app/legal_types.py, поскольку bind скрывает файлы образа.
Единственный редактируемый исходник контракта — legal_types.py в корне.

Compose также монтирует архив `./materials/knowledge-base.zip` readonly в
`/data/knowledge-base.zip`. Другой архив задаётся переменной `RAG_KB_HOST_PATH`
в окружении или корневом `.env`. Внутри backend явно заданы `DATA_DIR=/data`
и `RAG_KB_PATH=/data/knowledge-base.zip`; пути хоста из `.env` их не заменяют.
Архив должен существовать до запуска, `create_host_path: false` запрещает
подмену отсутствующего файла пустым каталогом. Исходная база не копируется в образ.

Production lifespan готовит настоящий RAG и агента перед readiness.
Для запуска нужны архив и настройки генератора в `.env`; hybrid и rerank также
требуют настроек соответствующих моделей. Для проверки индекса без сетевых
обращений задайте `RAG_SEARCH_MODE=bm25` и `RAG_RERANK_ENABLED=false`.
Создание клиента генератора проверяет его настройки, но не вызывает модель.

Проверка из корня с настроенным `.env`:

```bash
docker compose config --quiet
docker compose build backend
docker run --rm --network none --entrypoint python "$(docker compose config --images backend)" -c 'import main, legal_types; print(legal_types.__file__)'
docker compose up -d --no-deps --wait --wait-timeout 180 backend
docker compose exec -T backend python -c 'import main, legal_types; print(legal_types.__file__)'
docker compose exec -T backend python -c 'import json, urllib.request; print({p: json.load(urllib.request.urlopen("http://127.0.0.1:8000" + p, timeout=5)) for p in ("/system/health", "/system/ready")})'
```

Ожидаются /app/legal_types.py, ответы health {"status":"ok"} и ready {"ready":true}.
Готовность означает успешную подготовку индекса, в том числе допустимый BM25-fallback.
Ошибка подготовки прерывает startup. Обращение к `/chat` вызывает модели;
проверки health/readiness в режиме bm25 без rerank их не вызывают. Postgres не требуется.

## Время и диагностика

CSV_TIME_BUDGET по умолчанию 1050 секунд, максимум 1140 при серверном лимите 1200.
Индексация входит в бюджет. QUESTION_TIMEOUT_SECONDS по умолчанию 90 секунд;
дедлайн вопроса ограничен общим дедлайном. CLI: --time-budget и --question-timeout.
Синхронный Retriever должен самостоятельно соблюдать дедлайны: зависший код
обвязка принудительно не прерывает. CSV обрабатывается последовательно;
MAX_WORKERS пока не управляет параллелизмом.

Фабрика вызывается один раз до вопросов. CSV в finally вызывает необязательный
идемпотентный close() возвращённого Retriever, включая ошибки обработки.
При ошибке после возврата Retriever агентская фабрика тоже закрывает ресурс.
Ошибки внутри инициализации обслуживает сама RAG-фабрика. В web-сборке внешние
клиенты закрывает их владелец после завершения workers.

CSV атомарно сохраняется до первого вопроса и после каждого результата. При
исчерпании времени оставшиеся строки содержат явный технический ответ.
Ошибка настройки или индексации завершает процесс с кодом 1.

stderr содержит номер строки, статус, результат проверки и число поисков;
stdout — итоговую статистику rows, attempted, technical_errors, unprocessed,
elapsed_seconds. Вопросы, ответы и ключи эта обвязка не логирует. Настоящий
Retriever должен соблюдать те же правила. Полный CSV может содержать технические
ответы: проверять статистику вместе с логами и оценкой сервера.

## Оставшиеся проверки

1. Получить настоящий Retriever, реализовать фабрику и проверить поиск на базе.
2. Собрать ZIP, проверить расположение всех модулей и зависимости.
3. Выполнить технический сабмит, проверить вызовы модели и технические ошибки.
4. Разобрать ответы и источники, разделяя ошибки поиска и генерации.
5. Измерить длительность индексации и полного запуска до изменения параллелизма.

## Бюджет генератора

AgentConfig читает LLM_CONTEXT_WINDOW=1000000, RAG_CONTEXT_TOKENS=64000 и
AGENT_RETRIEVAL_TOP_K=8. ModelConfig использует MAX_TOKENS=2048 и TEMPERATURE=0,
сохраняя LLM_TIMEOUT=45 и LLM_RETRIES=2. LLM_MAX_REQUEST_BYTES=512000 задаёт
дополнительный предел фактического UTF-8 HTTP-тела до отправки.

Учитывается полный ввод каждого этапа, включая системные инструкции, метаданные,
candidate и issues, резерв выхода и запас max(1024, 10% оценки входа). Оценка —
один токен на три UTF-8 байта; это эвристика, которую нужно измерить на прокси.
При переполнении агент может повторить тот же поиск с меньшим top_k, заменяя
весь прежний комплект; текст не режется. Все виды повторов поиска расходуют
общий лимит двух вызовов на ответ и сохраняют исходный абсолютный deadline.
