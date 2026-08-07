import type { ApiEnvelope, ChatData, HealthData, Tool } from "./types";

const request = async <T>(path: string, init?: RequestInit): Promise<ApiEnvelope<T>> => {
  const isMultipart = typeof FormData !== "undefined" && init?.body instanceof FormData;
  const response = await fetch(path, { headers: { ...(isMultipart ? {} : { "Content-Type": "application/json" }), ...(init?.headers ?? {}) }, ...init });
  const body = await response.json() as ApiEnvelope<T>;
  if (!response.ok || !body.success) throw new Error(body.error?.message ?? "The agent service is unavailable.");
  return body;
};

export const api = {
  chat: (message: string, sessionId: string) => request<ChatData>("/chat", { method: "POST", body: JSON.stringify({ message, user_id: "dashboard-user", session_id: sessionId, metadata: { client: "agent-dashboard" } }) }),
  chatUpload: (message: string, sessionId: string, file: File) => {
    const form = new FormData();
    form.append("message", message);
    form.append("user_id", "dashboard-user");
    form.append("session_id", sessionId);
    form.append("file", file, file.name);
    return request<ChatData>("/chat/upload", { method: "POST", body: form });
  },
  health: () => request<HealthData>("/health"),
  tools: () => request<Tool[]>("/tools"),
  sessions: () => request<string[]>("/memory"),
  memory: (sessionId: string) => request<Array<{ role: "user" | "assistant"; content: string }>>(`/memory/${encodeURIComponent(sessionId)}`),
};
