import { describe, expect, it } from "vitest";
import {
  buildQuestion,
  emptyContext,
  highlightParts,
  historyFor,
} from "./model";
import type { AgentResult } from "@/shared/api/agent";
import { technicalFailure } from "@/shared/api/agent";
const result: AgentResult = {
  status: "answered",
  answer: "Подтверждённый ответ",
  citations: [],
  sources: [],
  missing_information: [],
  search_count: 1,
  verification: "checked",
};
describe("Передача обстоятельств и истории", () => {
  it("сохраняет точность периода, роли дат и название контрагента", () => {
    const question = buildQuestion(" Условия поставки? ", {
      ...emptyContext,
      delivery: "февраль 2025",
      signed: "2024",
      counterparty: "ООО «Альфа»",
    });
    expect(question).toContain("Дата поставки: февраль 2025");
    expect(question).toContain("Дата подписания договора: 2024");
    expect(question).not.toContain("2025-02-01");
    expect(question).toContain("Контрагент: ООО «Альфа»");
  });
  it("не добавляет пустые обстоятельства", () =>
    expect(buildQuestion("Вопрос", emptyContext)).toBe("Вопрос"));
  it("исключает сбои из истории и сохраняет уточнения", () => {
    expect(
      historyFor([
        { id: "1", question: "вопрос", result },
        { id: "2", question: "ошибка", error: "сбой" },
      ]),
    ).toEqual([
      { role: "user", content: "вопрос" },
      { role: "assistant", content: result.answer },
    ]);
    expect(historyFor([])).toEqual([]);
  });
});
describe("Просмотр источников", () => {
  it("подсвечивает точную цитату без изменения исходника", () => {
    const parts = highlightParts("До. Норма. После.", "Норма.");
    expect(parts.map((p) => p.text).join("")).toBe("До. Норма. После.");
    expect(parts.filter((p) => p.marked)).toEqual([
      { text: "Норма.", marked: true },
    ]);
  });
  it("не придумывает совпадение отсутствующей цитаты", () =>
    expect(highlightParts("Норма", "Другая норма")).toEqual([
      { text: "Норма", marked: false },
    ]));
  it("различает технический сбой и нехватку оснований", () => {
    expect(
      technicalFailure({
        ...result,
        status: "insufficient_evidence",
        verification: "technical_error",
      }),
    ).toBe(true);
    expect(
      technicalFailure({
        ...result,
        status: "insufficient_evidence",
        verification: "template_checked",
      }),
    ).toBe(false);
  });
});
