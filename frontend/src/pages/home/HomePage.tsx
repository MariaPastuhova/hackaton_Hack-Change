import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  askAgent,
  checkHealth,
  checkReady,
  errorText,
  getDocument,
  technicalFailure,
} from "@/shared/api/agent";
import type { AgentResult, Source } from "@/shared/api/agent";
import { Button } from "@/shared/ui/Button";
import {
  buildQuestion,
  contextLabels,
  emptyContext,
  highlightParts,
  historyFor,
} from "./model";
import type { Context, Conversation, Turn } from "./model";
import "./workspace.css";

const uid = () => crypto.randomUUID();
const fresh = (): Conversation => ({
  id: uid(),
  title: "Новый диалог",
  turns: [],
});
const statusLabels: Record<AgentResult["status"], string> = {
  answered: "Ответ сформирован",
  partial: "Частичный ответ",
  needs_clarification: "Нужно уточнение",
  insufficient_evidence: "Недостаточно оснований",
};
const examples = [
  "Какая арендная плата по договору с ООО «Северный Склад»?",
  "Какой максимальный срок испытания можно установить главному бухгалтеру?",
  "Кто согласовывает договор и в какие сроки?",
];

export function HomePage() {
  const [conversations, setConversations] = useState<Conversation[]>(() => [
    fresh(),
  ]);
  const [activeId, setActiveId] = useState("");
  const active =
    conversations.find((c) => c.id === activeId) || conversations[0];
  const [question, setQuestion] = useState("");
  const [context, setContext] = useState<Context>(emptyContext);
  const [pending, setPending] = useState<{
    conversation: string;
    turn: string;
    since: number;
  } | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [selected, setSelected] = useState<{
    source: Source;
    quote: string;
  } | null>(null);
  const [viewFull, setViewFull] = useState(false);
  const [notice, setNotice] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const mark = useRef<HTMLElement>(null);
  const health = useQuery({
    queryKey: ["health"],
    queryFn: checkHealth,
    refetchInterval: 30000,
    retry: false,
  });
  const ready = useQuery({
    queryKey: ["ready"],
    queryFn: checkReady,
    refetchInterval: 15000,
    retry: false,
  });
  const document = useQuery({
    queryKey: ["document", selected?.source.document_id],
    queryFn: () => getDocument(selected!.source.document_id),
    enabled: !!selected && viewFull,
    retry: false,
  });
  const busy = pending?.conversation === active.id;
  const composed = buildQuestion(question, context);
  const history = historyFor(active.turns);
  const atLimit = history.length > 100;

  useEffect(() => {
    if (!pending) return;
    const update = () =>
      setSeconds(Math.floor((Date.now() - pending.since) / 1000));
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [pending]);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [active.id, active.turns.length, pending]);
  useEffect(() => {
    if (viewFull && document.data)
      mark.current?.scrollIntoView({ block: "center" });
  }, [viewFull, document.data, selected]);

  const updateTurn = (
    conversationId: string,
    turnId: string,
    patch: Partial<Turn>,
  ) => {
    setConversations((all) =>
      all.map((c) =>
        c.id === conversationId
          ? {
              ...c,
              turns: c.turns.map((t) =>
                t.id === turnId ? { ...t, ...patch } : t,
              ),
            }
          : c,
      ),
    );
  };
  async function send(retry?: Turn) {
    if (
      pending ||
      !ready.data?.ready ||
      ready.isError ||
      health.isError ||
      (!retry && (!question.trim() || composed.length > 60000)) ||
      atLimit
    )
      return;
    const id = active.id;
    const turnId = retry?.id || uid();
    const text = retry?.question || composed;
    const previous = historyFor(
      retry
        ? active.turns.slice(
            0,
            active.turns.findIndex((t) => t.id === retry.id),
          )
        : active.turns,
    );
    if (retry) updateTurn(id, turnId, { error: undefined, result: undefined });
    else {
      setConversations((all) =>
        all.map((c) =>
          c.id === id
            ? {
                ...c,
                title: c.turns.length ? c.title : question.trim().slice(0, 55),
                turns: [...c.turns, { id: turnId, question: text }],
              }
            : c,
        ),
      );
      setQuestion("");
      setContext(emptyContext);
    }
    setPending({ conversation: id, turn: turnId, since: Date.now() });
    try {
      updateTurn(id, turnId, {
        result: await askAgent(text, previous),
        error: undefined,
      });
    } catch (error) {
      updateTurn(id, turnId, { error: errorText(error) });
    } finally {
      setPending(null);
    }
  }
  function openSource(source: Source, quote: string) {
    setSelected({ source, quote });
    setViewFull(false);
  }
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice("Ответ скопирован");
    } catch {
      setNotice("Копирование недоступно. Выделите текст ответа вручную.");
    }
  }
  function newChat() {
    const c = fresh();
    setConversations((all) => [c, ...all]);
    setActiveId(c.id);
    setQuestion("");
    setContext(emptyContext);
    setSelected(null);
  }
  const technical = selected?.source;

  return (
    <div className="workspace">
      <aside className="sidebar">
        <button
          className="brand"
          type="button"
          onClick={newChat}
          aria-label="Начать новый диалог"
        >
          <span className="brand-icon">§</span>
          <span>
            Правовая опора<small>Юридический ассистент</small>
          </span>
        </button>
        <Button fullWidth onClick={newChat}>
          ＋ Новый диалог
        </Button>
        <p className="section-label">ДИАЛОГИ В ЭТОЙ ВКЛАДКЕ</p>
        <nav aria-label="Диалоги">
          {conversations.map((c) => (
            <button
              className={`conversation ${c.id === active.id ? "active" : ""}`}
              key={c.id}
              onClick={() => {
                setActiveId(c.id);
                setQuestion("");
                setContext(emptyContext);
                setSelected(null);
              }}
            >
              {c.title}
              {pending?.conversation === c.id && <span> · …</span>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <p>Ответы по предоставленной базе знаний</p>
          <small>Переписка хранится до перезагрузки вкладки.</small>
        </div>
      </aside>
      <main className="main-area">
        <header className="topbar">
          <div>
            <span className="section-label">РАБОЧЕЕ ПРОСТРАНСТВО</span>
            <h1>Юридический ассистент</h1>
          </div>
          <div className="service-status" role="status">
            <span
              className={`dot ${health.data?.status === "ok" && ready.data?.ready ? "online" : ""}`}
            />
            {health.isPending || ready.isPending
              ? "Проверяем сервис"
              : health.isError
                ? "Нет связи с сервером"
                : ready.data?.ready
                  ? "Готов к работе"
                  : "Сервис не готов"}
            <button
              className="text-button"
              onClick={() => {
                void health.refetch();
                void ready.refetch();
              }}
              aria-label="Обновить состояние сервиса"
            >
              ↻
            </button>
          </div>
        </header>
        <div className="messages" aria-label="Переписка">
          {!active.turns.length && (
            <section className="welcome">
              <span className="welcome-icon">§</span>
              <p className="section-label">ОТ ВОПРОСА К ОСНОВАНИЮ</p>
              <h2>
                Разберём вашу
                <br />
                юридическую задачу
              </h2>
              <p>
                Найдём положения в документах, сопоставим условия и покажем, на
                чём основан ответ.
              </p>
              <div className="examples">
                {examples.map((text) => (
                  <button key={text} onClick={() => setQuestion(text)}>
                    {text}
                    <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </div>
            </section>
          )}
          {active.turns.map((turn) => (
            <article className="turn" key={turn.id}>
              <div className="question">
                <span className="message-label">ВЫ</span>
                <p>{turn.question}</p>
              </div>
              <div className="response">
                <span className="message-label">ПРАВОВАЯ ОПОРА</span>
                {turn.result && (
                  <>
                    <span
                      className={`badge ${technicalFailure(turn.result) ? "warning" : turn.result.status}`}
                    >
                      {technicalFailure(turn.result)
                        ? "Не удалось завершить обработку"
                        : statusLabels[turn.result.status]}
                    </span>
                    <div className="answer-text">{turn.result.answer}</div>
                    {turn.result.missing_information.length > 0 && (
                      <div className="missing">
                        <strong>Что нужно уточнить</strong>
                        <ul>
                          {turn.result.missing_information.map((item, i) => (
                            <li key={i}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {technicalFailure(turn.result) && (
                      <p className="error">
                        Обработка ограничена по технической причине. Это не
                        означает, что ответа нет в базе.{" "}
                        {turn.id ===
                          active.turns[active.turns.length - 1]?.id && (
                          <button
                            className="text-button"
                            disabled={!!pending}
                            onClick={() => void send(turn)}
                          >
                            Повторить обработку
                          </button>
                        )}
                      </p>
                    )}
                    {turn.result.citations.length > 0 && (
                      <div className="citations">
                        <h3>Подтверждающие положения</h3>
                        {turn.result.citations.map((citation, i) => {
                          const source = turn.result!.sources.find(
                            (s) => s.chunk_id === citation.chunk_id,
                          );
                          return (
                            <button
                              className="citation"
                              aria-label={`${i + 1} ${source?.title || "Источник недоступен"}: открыть цитату`}
                              key={i}
                              disabled={!source}
                              onClick={() =>
                                source && openSource(source, citation.quote)
                              }
                            >
                              <span className="source-number">{i + 1}</span>
                              <span>
                                <strong>
                                  {source?.title || "Источник недоступен"}
                                </strong>
                                <q>{citation.quote}</q>
                                {source?.clause && (
                                  <small>Пункт {source.clause}</small>
                                )}
                              </span>
                              <span aria-hidden="true">↗</span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                    {turn.result.sources.length > 0 && (
                      <details className="found-sources">
                        <summary>
                          Источники ответа · {turn.result.sources.length}
                        </summary>
                        {turn.result.sources.map((source) => (
                          <button
                            key={source.chunk_id}
                            onClick={() => openSource(source, source.text)}
                          >
                            {source.title}
                            {source.clause ? ` · ${source.clause}` : ""}
                            <small>
                              {turn.result!.citations.some(
                                (c) => c.chunk_id === source.chunk_id,
                              )
                                ? "Процитирован в ответе"
                                : "Найден при поиске"}
                            </small>
                          </button>
                        ))}
                      </details>
                    )}
                    <div className="response-footer">
                      <button
                        className="text-button"
                        onClick={() => void copy(turn.result!.answer)}
                      >
                        Копировать ответ
                      </button>
                      <details>
                        <summary>Сведения об обработке</summary>
                        <p>
                          Поисковых запросов: {turn.result.search_count}
                          <br />
                          Результат проверки: {turn.result.verification}
                        </p>
                      </details>
                    </div>
                  </>
                )}
                {turn.error && (
                  <div className="error" role="alert">
                    <p>{turn.error}</p>
                    <button
                      className="text-button"
                      disabled={
                        !!pending ||
                        turn.id !== active.turns[active.turns.length - 1]?.id
                      }
                      onClick={() => void send(turn)}
                    >
                      Повторить запрос
                    </button>
                  </div>
                )}
                {pending?.turn === turn.id && (
                  <p className="waiting" role="status">
                    Обрабатываем запрос · {seconds} с
                    <span className="waiting-dots">…</span>
                  </p>
                )}
              </div>
            </article>
          ))}
          <div ref={end} />
        </div>
        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          {atLimit && (
            <p className="error">
              Достигнут лимит истории. Создайте новый диалог, чтобы сохранить
              полный контекст.
            </p>
          )}
          <details className="context-form">
            <summary>
              ＋ Обстоятельства дела <small>необязательно</small>
            </summary>
            <div className="context-grid">
              {(Object.keys(contextLabels) as (keyof Context)[]).map((key) => (
                <label key={key}>
                  {contextLabels[key]}
                  <input
                    value={context[key]}
                    maxLength={2000}
                    onChange={(e) =>
                      setContext((c) => ({ ...c, [key]: e.target.value }))
                    }
                    placeholder={
                      key === "contract"
                        ? "Например, А-08/2024"
                        : key === "counterparty"
                          ? "Полное наименование"
                          : "Дата, месяц, год или период"
                    }
                  />
                </label>
              ))}
            </div>
            <p>
              Указывайте только известные обстоятельства. Разные даты могут
              влиять на разные условия договора.
            </p>
          </details>
          <label className="sr-only" htmlFor="question">
            Ваш вопрос
          </label>
          <textarea
            id="question"
            value={question}
            maxLength={60000}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Задайте вопрос по документам…"
            rows={3}
            onKeyDown={(event) => {
              if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                void send();
              }
            }}
          />
          <div className="composer-actions">
            <small>
              {composed.length > 60000
                ? "Вопрос с обстоятельствами превышает 60 000 символов"
                : "Ctrl / ⌘ + Enter — отправить"}
            </small>
            <Button
              type="submit"
              disabled={
                !!pending ||
                !question.trim() ||
                composed.length > 60000 ||
                atLimit ||
                !ready.data?.ready ||
                ready.isError ||
                health.isError
              }
            >
              {busy ? "Обрабатываем…" : "Отправить ↑"}
            </Button>
          </div>
        </form>
        <p className="notice" role="status">
          {notice || "Проверяйте основания ответа по приведённым документам."}
        </p>
      </main>
      <aside
        className={`document-panel ${selected ? "is-open" : ""}`}
        aria-label="Просмотр источника"
      >
        <header>
          <div>
            <span className="section-label">ИСТОЧНИКИ</span>
            <h2>{selected ? "Основание ответа" : "Документы и цитаты"}</h2>
          </div>
          {selected && (
            <button
              className="text-button"
              onClick={() => setSelected(null)}
              aria-label="Закрыть источник"
            >
              ✕
            </button>
          )}
        </header>
        {!selected ? (
          <div className="document-empty">
            <span>▤</span>
            <h3>Проверьте каждый вывод</h3>
            <p>
              Выберите цитату под ответом. Здесь откроется фрагмент и полный
              текст документа.
            </p>
          </div>
        ) : (
          <div className="document-body">
            <h3>{selected.source.title}</h3>
            <dl className="metadata">
              {Object.entries({
                Пункт: technical?.clause,
                Страница: technical?.page,
                Договор: technical?.contract_id,
                Контрагент: technical?.counterparty,
                Редакция: technical?.revision,
                "Действует с": technical?.valid_from,
                "Действует до": technical?.valid_to,
              })
                .filter(([, value]) => value != null && value !== "")
                .map(([key, value]) => (
                  <div key={key}>
                    <dt>{key}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
            </dl>
            <details className="source-identifiers">
              <summary>Идентификаторы источника</summary>
              <p>
                Документ: {technical?.document_id}
                <br />
                Фрагмент: {technical?.chunk_id || "—"}
                <br />
                Контрагент: {technical?.counterparty_id || "—"}
                <br />
                Диапазон символов: {technical?.start_char ?? "—"}–
                {technical?.end_char ?? "—"}
              </p>
            </details>
            {!technical?.valid_from && !technical?.valid_to && (
              <p className="muted">
                Границы действия не указаны в метаданных источника.
              </p>
            )}
            {!!technical?.amended_clauses?.length && (
              <p>Изменённые пункты: {technical.amended_clauses.join(", ")}</p>
            )}
            {technical?.amends_document_id && (
              <p>
                Изменяет документ:{" "}
                <button
                  className="text-button"
                  onClick={() => {
                    setSelected({
                      source: {
                        chunk_id: "",
                        document_id: technical.amends_document_id!,
                        title: "Связанный документ",
                        text: "",
                        amended_clauses: [],
                        date_conditions: [],
                      },
                      quote: "",
                    });
                    setViewFull(true);
                  }}
                >
                  {technical.amends_document_id}
                </button>
              </p>
            )}
            {!!technical?.date_conditions?.length && (
              <details>
                <summary>Условия применения</summary>
                {technical.date_conditions.map((condition, i) => (
                  <p key={i}>{condition.evidence}</p>
                ))}
              </details>
            )}
            <div className="document-tabs">
              <button
                className={!viewFull ? "selected" : ""}
                onClick={() => setViewFull(false)}
              >
                Фрагмент
              </button>
              <button
                className={viewFull ? "selected" : ""}
                onClick={() => setViewFull(true)}
              >
                Полный документ
              </button>
            </div>
            {!viewFull && (
              <>
                <blockquote>
                  {selected.quote || selected.source.text}
                </blockquote>
                {selected.quote !== selected.source.text && (
                  <details>
                    <summary>Контекст цитаты</summary>
                    <pre>{selected.source.text}</pre>
                  </details>
                )}
              </>
            )}
            {viewFull &&
              (document.isPending ? (
                <p role="status">Загружаем документ…</p>
              ) : document.isError ? (
                <div className="error" role="alert">
                  <p>{errorText(document.error)}</p>
                  <button onClick={() => void document.refetch()}>
                    Повторить
                  </button>
                </div>
              ) : (
                document.data && (
                  <>
                    <h3>{document.data.title}</h3>
                    <small>{document.data.source_filename}</small>
                    {selected.quote &&
                      !document.data.text.includes(selected.quote) && (
                        <p className="muted">
                          Точная цитата не найдена в текущем тексте документа.
                          Сверьте фрагмент отдельно.
                        </p>
                      )}
                    <pre className="full-document">
                      {highlightParts(document.data.text, selected.quote).map(
                        (part, i) =>
                          part.marked ? (
                            <mark ref={mark} key={i}>
                              {part.text}
                            </mark>
                          ) : (
                            part.text
                          ),
                      )}
                    </pre>
                  </>
                )
              ))}
          </div>
        )}
      </aside>
    </div>
  );
}
