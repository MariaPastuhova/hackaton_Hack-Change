import axios from "axios";
import { apiClient } from "./client";

export interface Message {
  role: "user" | "assistant";
  content: string;
}
export interface Source {
  chunk_id: string;
  document_id: string;
  title: string;
  text: string;
  clause?: string | null;
  page?: number | null;
  contract_id?: string | null;
  counterparty?: string | null;
  counterparty_id?: string | null;
  revision?: string | null;
  valid_from?: string | null;
  valid_to?: string | null;
  amends_document_id?: string | null;
  amended_clauses: string[];
  date_conditions: {
    event_kind: string;
    operator: string;
    value: string;
    evidence: string;
  }[];
  start_char?: number | null;
  end_char?: number | null;
}
export interface AgentResult {
  status:
    "answered" | "partial" | "needs_clarification" | "insufficient_evidence";
  answer: string;
  sources: Source[];
  citations: { chunk_id: string; quote: string }[];
  missing_information: string[];
  search_count: number;
  verification: string;
}
export interface Document {
  document_id: string;
  title: string;
  source_filename: string;
  text: string;
}
export const askAgent = async (question: string, history: Message[]) =>
  (await apiClient.post<AgentResult>("/chat", { question, history })).data;
export const getDocument = async (id: string) =>
  (await apiClient.get<Document>(`/documents/${encodeURIComponent(id)}`)).data;
export const checkHealth = async () =>
  (await apiClient.get<{ status: string }>("/system/health", { timeout: 5000 }))
    .data;
export const checkReady = async () =>
  (await apiClient.get<{ ready: boolean }>("/system/ready", { timeout: 5000 }))
    .data;
export function errorText(error: unknown): string {
  if (axios.isAxiosError(error)) {
    if (error.code === "ECONNABORTED")
      return "Время ожидания истекло. Запрос мог продолжить выполняться на сервере. Повторите позже.";
    if (error.response?.status === 404)
      return "Документ не найден в текущей базе знаний.";
    if (error.response?.status === 422)
      return "Проверьте длину вопроса и истории диалога.";
    if (error.response?.status === 503)
      return "Сервис ещё не готов или временно недоступен.";
  }
  return "Не удалось получить данные. Проверьте соединение и повторите запрос.";
}
export const technicalFailure = (result: AgentResult) =>
  [
    "technical_error",
    "time_limit",
    "context_limit",
    "retrieval_limit",
  ].includes(result.verification);
