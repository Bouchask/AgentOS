export type ApiEnvelope<T> = { success: boolean; data: T; error: { code: string; message: string } | null; metadata: { request_id?: string; latency_ms?: number } };
export type PdfArtifact = { preview_url: string; download_url: string };
export type ChatAttachment = { filename: string; media_type: string; characters?: number };
export type ChatData = { message: string; model: string | null; tool_used: string | null; pdf?: PdfArtifact | null; attachment?: ChatAttachment | null };
export type Tool = { name: string; description: string; server_name: string; enabled: boolean };
export type HealthData = { application: string; version: string; orchestrator: Record<string, unknown>; mcp: { status: string; tools: Array<{ name: string; status: string }> }; memory: boolean };
export type Conversation = { role: "user" | "assistant"; content: string; pdf?: PdfArtifact | null };
export type SessionSummary = { id: string; preview: string; turns: number };
