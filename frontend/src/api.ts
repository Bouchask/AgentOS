import type { ApiEnvelope, ChatData, HealthData, Tool } from "./types";

const request = async <T>(path: string, init?: RequestInit): Promise<ApiEnvelope<T>> => {
  const response = await fetch(path, { headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) }, ...init });
  const body = await response.json() as ApiEnvelope<T>;
  if (!response.ok || !body.success) throw new Error(body.error?.message ?? "The agent service is unavailable.");
  return body;
};

export const api = {
  chat: (message: string, sessionId: string) => request<ChatData>("/chat", { method: "POST", body: JSON.stringify({ message, user_id: "dashboard-user", session_id: sessionId, metadata: { client: "agent-dashboard" } }) }),
  health: () => request<HealthData>("/health"),
  tools: () => request<Tool[]>("/tools"),
  memory: (sessionId: string) => request<Array<{ role: "user" | "assistant"; content: string }>>(`/memory/${encodeURIComponent(sessionId)}`),
};
