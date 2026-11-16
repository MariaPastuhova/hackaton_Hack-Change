import type { AgentResult, Message } from "@/shared/api/agent";

export interface Turn {
  id: string;
  question: string;
  result?: AgentResult;
  error?: string;
}
export interface Conversation {
  id: string;
  title: string;
  turns: Turn[];
}
export type Context = Record<
  | "contract"
  | "counterparty"
  | "legal"
  | "signed"
  | "specification"
  | "delivery",
  string
>;
export const emptyContext: Context = {
  contract: "",
  counterparty: "",
  legal: "",
  signed: "",
  specification: "",
  delivery: "",
};
export const contextLabels: Record<keyof Context, string> = {
  contract: "Номер договора",
  counterparty: "Контрагент",
  legal: "Дата применения нормы / события",
  signed: "Дата подписания договора",
  specification: "Дата подписания спецификации",
  delivery: "Дата поставки",
};
export function buildQuestion(question: string, context: Context): string {
  const details = (Object.keys(context) as (keyof Context)[])
    .filter((key) => context[key].trim())
    .map((key) => `${contextLabels[key]}: ${context[key].trim()}`);
  return [
    question.trim(),
    ...(details.length
      ? ["Обстоятельства, указанные пользователем:\n" + details.join("\n")]
      : []),
  ].join("\n\n");
}
export function historyFor(turns: Turn[]): Message[] {
  return turns
    .filter((t) => t.result)
    .flatMap((t) => [
      { role: "user" as const, content: t.question },
      { role: "assistant" as const, content: t.result!.answer },
    ]);
}
export function highlightParts(
  text: string,
  quote: string,
): { text: string; marked: boolean }[] {
  const start = quote ? text.indexOf(quote) : -1;
  if (start < 0) return [{ text, marked: false }];
  return [
    { text: text.slice(0, start), marked: false },
    { text: quote, marked: true },
    { text: text.slice(start + quote.length), marked: false },
  ];
}
