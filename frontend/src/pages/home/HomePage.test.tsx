// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  askAgent,
  checkHealth,
  checkReady,
  getDocument,
} from "@/shared/api/agent";
import type { AgentResult, Source } from "@/shared/api/agent";
import { HomePage } from "./HomePage";
vi.mock("@/shared/api/agent", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/shared/api/agent")>()),
  askAgent: vi.fn(),
  checkHealth: vi.fn(),
  checkReady: vi.fn(),
  getDocument: vi.fn(),
}));
const source: Source = {
  document_id: "doc-1",
  chunk_id: "chunk-1",
  title: "Договор аренды",
  text: "3.1 Плата — 450 000 рублей.",
  clause: "3.1",
  amended_clauses: [],
  date_conditions: [],
};
const result: AgentResult = {
  status: "answered",
  answer: "Плата — 450 000 рублей.",
  sources: [source],
  citations: [{ chunk_id: "chunk-1", quote: "450 000 рублей" }],
  missing_information: [],
  search_count: 1,
  verification: "checked",
};
const clients: QueryClient[] = [];
function mount() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 } },
  });
  clients.push(client);
  return render(
    <QueryClientProvider client={client}>
      <HomePage />
    </QueryClientProvider>,
  );
}
async function send(text: string) {
  fireEvent.change(screen.getByLabelText("Ваш вопрос"), {
    target: { value: text },
  });
  await waitFor(() =>
    expect(
      (screen.getByRole("button", { name: "Отправить ↑" }) as HTMLButtonElement)
        .disabled,
    ).toBe(false),
  );
  fireEvent.click(screen.getByRole("button", { name: "Отправить ↑" }));
}
beforeEach(() => {
  vi.clearAllMocks();
  HTMLElement.prototype.scrollIntoView = vi.fn();
  vi.mocked(checkHealth).mockResolvedValue({ status: "ok" });
  vi.mocked(checkReady).mockResolvedValue({ ready: true });
  vi.mocked(askAgent).mockResolvedValue(result);
  vi.mocked(getDocument).mockResolvedValue({
    document_id: "doc-1",
    title: "Договор аренды",
    source_filename: "аренда.txt",
    text: "Начало. 450 000 рублей. Конец.",
  });
});
afterEach(() => {
  cleanup();
  clients.forEach((c) => c.clear());
  clients.length = 0;
});
describe("Рабочее место юриста", () => {
  it("передаёт обстоятельства и открывает полный источник с точной подсветкой", async () => {
    mount();
    fireEvent.change(screen.getByLabelText("Дата поставки"), {
      target: { value: "февраль 2025" },
    });
    await send("Сколько платить?");
    await screen.findByText("Ответ сформирован");
    expect(askAgent).toHaveBeenCalledWith(
      expect.stringContaining("Дата поставки: февраль 2025"),
      [],
    );
    fireEvent.click(screen.getByRole("button", { name: /1 Договор аренды/ }));
    fireEvent.click(screen.getByRole("button", { name: "Полный документ" }));
    await screen.findByText("аренда.txt");
    expect(getDocument).toHaveBeenCalledWith("doc-1");
    expect(document.querySelector("mark")?.textContent).toBe("450 000 рублей");
    expect(checkHealth).toHaveBeenCalled();
    expect(checkReady).toHaveBeenCalled();
  });
  it("продолжает уточнение и изолирует новый диалог", async () => {
    vi.mocked(askAgent).mockResolvedValueOnce({
      ...result,
      status: "needs_clarification",
      answer: "Укажите договор.",
      missing_information: ["Номер договора"],
    });
    mount();
    await send("Какие условия?");
    await screen.findByText("Нужно уточнение");
    await send("А-08/2024");
    await screen.findByText("Ответ сформирован");
    expect(vi.mocked(askAgent).mock.calls[1][1]).toEqual([
      { role: "user", content: "Какие условия?" },
      { role: "assistant", content: "Укажите договор." },
    ]);
    fireEvent.click(screen.getByRole("button", { name: "＋ Новый диалог" }));
    await send("Независимый вопрос");
    await screen.findByText("Ответ сформирован");
    expect(vi.mocked(askAgent).mock.calls[2][1]).toEqual([]);
  });
  it("сохраняет вопрос при сетевом сбое и повторяет без дублирования истории", async () => {
    vi.mocked(askAgent).mockRejectedValueOnce(new Error("Network"));
    mount();
    await send("Проверить договор");
    fireEvent.click(
      await screen.findByRole("button", { name: "Повторить запрос" }),
    );
    await screen.findByText("Ответ сформирован");
    expect(askAgent).toHaveBeenLastCalledWith("Проверить договор", []);
    expect(
      screen.getAllByText("Проверить договор", { selector: "p" }),
    ).toHaveLength(1);
  });
  it("показывает техническую ошибку отдельно от отсутствия оснований", async () => {
    vi.mocked(askAgent).mockResolvedValue({
      ...result,
      status: "insufficient_evidence",
      verification: "time_limit",
      answer: "Превышен лимит времени",
      sources: [],
      citations: [],
    });
    mount();
    await send("Вопрос");
    await screen.findByText("Не удалось завершить обработку");
    expect(screen.queryByText("Недостаточно оснований")).toBeNull();
  });
  it("сообщает о недоступном полном документе и позволяет повторить загрузку", async () => {
    vi.mocked(getDocument).mockRejectedValueOnce(new Error("Unavailable"));
    mount();
    await send("Вопрос");
    await screen.findByText("Ответ сформирован");
    fireEvent.click(screen.getByRole("button", { name: /1 Договор аренды/ }));
    fireEvent.click(screen.getByRole("button", { name: "Полный документ" }));
    fireEvent.click(await screen.findByRole("button", { name: "Повторить" }));
    await screen.findByText("аренда.txt");
  });
  it("блокирует отправку при неготовом сервисе", async () => {
    vi.mocked(checkReady).mockResolvedValue({ ready: false });
    mount();
    await screen.findByText("Сервис не готов");
    fireEvent.change(screen.getByLabelText("Ваш вопрос"), {
      target: { value: "Вопрос" },
    });
    expect(
      (screen.getByRole("button", { name: "Отправить ↑" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    fireEvent.keyDown(screen.getByLabelText("Ваш вопрос"), {
      key: "Enter",
      ctrlKey: true,
    });
    expect(askAgent).not.toHaveBeenCalled();
  });
  it.each([
    ["partial", "Частичный ответ"],
    ["insufficient_evidence", "Недостаточно оснований"],
  ] as const)("отображает %s и недостающие сведения", async (status, label) => {
    vi.mocked(askAgent).mockResolvedValue({
      ...result,
      status,
      missing_information: ["Нужна старая редакция закона"],
    });
    mount();
    await send("Вопрос");
    await screen.findByText(label);
    expect(screen.getByText("Нужна старая редакция закона")).toBeTruthy();
  });
  it("оставляет отложенный ответ в исходном диалоге после переключения", async () => {
    let resolve!: (value: AgentResult) => void;
    vi.mocked(askAgent).mockReturnValueOnce(
      new Promise((done) => {
        resolve = done;
      }),
    );
    mount();
    await send("Первый вопрос");
    fireEvent.click(screen.getByRole("button", { name: "＋ Новый диалог" }));
    resolve(result);
    await waitFor(() => expect(screen.queryByText("Обрабатываем…")).toBeNull());
    expect(screen.queryByText("Ответ сформирован")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Первый вопрос" }));
    await screen.findByText("Ответ сформирован");
  });
});
