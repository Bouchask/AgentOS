import { ChangeEvent, FormEvent, KeyboardEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { api } from "./api";
import type { Conversation, HealthData, PdfArtifact, SessionSummary, Tool } from "./types";

const SESSION_STORAGE_KEY = "agent-os-session-id";
const initialMessage: Conversation = { role: "assistant", content: "I’m ready. Ask me to reason, search, inspect, or analyze." };
const prompts = ["Explain how the MCP layer works", "Search for the latest Model Context Protocol information", "Analyze the benefits of dependency injection"];

function createSessionId(): string {
  const generated = crypto.randomUUID();
  try { window.localStorage.setItem(SESSION_STORAGE_KEY, generated); } catch { /* Storage may be disabled; the in-memory ID still works. */ }
  return generated;
}

function loadSessionId(): string {
  try {
    const stored = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (stored) return stored;
  } catch { /* Storage may be disabled; fall back to a new session. */ }
  return createSessionId();
}

function rememberSessionId(sessionId: string): void {
  try { window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId); } catch { /* Storage may be disabled. */ }
}

function App() {
  const reduceMotion = useReducedMotion();
  const [sessionId, setSessionId] = useState(loadSessionId);
  const [messages, setMessages] = useState<Conversation[]>([initialMessage]);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthData | null>(null);
  const [tools, setTools] = useState<Tool[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [latestPdf, setLatestPdf] = useState<PdfArtifact | null>(null);
  const [attachedPdf, setAttachedPdf] = useState<File | null>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const refreshSessions = async () => {
    try {
      const result = await api.sessions();
      const summaries = await Promise.all(result.data.map(async (id): Promise<SessionSummary | null> => {
        try {
          const history = await api.memory(id);
          const firstUserMessage = history.data.find((turn) => turn.role === "user")?.content ?? "Empty conversation";
          return { id, preview: firstUserMessage, turns: Math.floor(history.data.length / 2) };
        } catch {
          return null;
        }
      }));
      setSessions(summaries.filter((summary): summary is SessionSummary => summary !== null));
    } catch {
      // The sidebar remains usable when the backend is unavailable.
    }
  };
  useEffect(() => {
    let active = true;
    void api.memory(sessionId).then((result) => {
      if (active && result.data.length) {
        setMessages((current) => current.length === 1 && current[0] === initialMessage ? result.data : current);
      }
    }).catch(() => {
      // Chat remains usable when an older backend has no memory endpoint.
    });
    return () => { active = false; };
  }, [sessionId]);
  useEffect(() => { void refreshSessions(); }, []);
  useEffect(() => {
    const textarea = composerRef.current ?? document.getElementById("prompt") as HTMLTextAreaElement | null;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 168)}px`;
  }, [prompt]);
  const [activeView, setActiveView] = useState<"workspace" | "tools">("workspace");
  const openSession = async (id: string) => {
    if (busy) return;
    rememberSessionId(id);
    setSessionId(id);
    setActiveView("workspace");
    setLatestPdf(null);
    try {
      const result = await api.memory(id);
      setMessages(result.data.length ? result.data : [initialMessage]);
      setError(null);
    } catch {
      setError("Unable to load that conversation.");
    }
  };
  useEffect(() => { void Promise.all([api.health(), api.tools()]).then(([h, t]) => { setHealth(h.data); setTools(t.data); }).catch(() => setError("Backend is offline. Start the API to connect your agent.")); }, []);
  const healthyTools = useMemo(() => health?.mcp.tools.filter((tool) => tool.status === "healthy").length ?? 0, [health]);
  const handlePdfSelect = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = event.target.files?.[0];
    event.target.value = "";
    if (!selected) return;
    if (!selected.name.toLowerCase().endsWith(".pdf") || selected.type && selected.type !== "application/pdf") {
      setError("Please select a PDF file.");
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("PDF uploads are limited to 10 MB.");
      return;
    }
    setError(null);
    setAttachedPdf(selected);
  };
  const submit = async (event?: FormEvent, sample?: string) => {
    event?.preventDefault(); const message = (sample ?? prompt).trim(); if ((!message && !attachedPdf) || busy) return;
    const file = attachedPdf;
    const visibleMessage = message || `Analyze uploaded PDF: ${file?.name ?? "document.pdf"}`;
    setError(null); setMessages((current) => [...current, { role: "user", content: visibleMessage }]); setPrompt(""); setAttachedPdf(null); setBusy(true);
    try { const result = file ? await api.chatUpload(message || "Analyze the uploaded resume and summarize the candidate's experience, skills, and education.", sessionId, file) : await api.chat(message, sessionId); const pdf = result.data.pdf ?? (result.metadata as { pdf?: PdfArtifact } | undefined)?.pdf ?? null; setLatestPdf(pdf); setMessages((current) => [...current, { role: "assistant", content: result.data.message, pdf }]); void refreshSessions(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "The request failed."); }
    finally { setBusy(false); }
  };
  const handleComposerKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submit(undefined);
    }
  };
  return <main className="shell">
    <aside className="sidebar"><a className="brand" href="#workspace"><span className="brand-mark">A</span><span>Agent<span className="gradient-text">OS</span></span></a>
      <nav aria-label="Primary navigation"><button className={activeView === "workspace" ? "nav-item active" : "nav-item"} onClick={() => setActiveView("workspace")}><span>◈</span> Workspace</button><button className={activeView === "tools" ? "nav-item active" : "nav-item"} onClick={() => setActiveView("tools")}><span>⌘</span> Tool registry <b>{tools.length}</b></button></nav>
      <section className="session-history" aria-label="Saved conversations"><div className="history-heading"><span>RECENT CHATS</span><button type="button" onClick={() => void refreshSessions()} aria-label="Refresh saved conversations">↻</button></div><div className="session-list">{sessions.length ? sessions.map((session) => <button type="button" className={`session-item ${session.id === sessionId ? "active" : ""}`} key={session.id} onClick={() => void openSession(session.id)} disabled={busy}><span className="session-dot" /><span className="session-copy"><strong>{session.preview}</strong><small>{session.turns} {session.turns === 1 ? "turn" : "turns"}</small></span></button>) : <p className="empty-sessions">Your saved conversations will appear here.</p>}</div></section>
      <div className="sidebar-footer"><div className="live-status"><i /> <span>{health ? "Backend connected" : "Connecting…"}</span></div><p>Local-first agent runtime<br />Session · {sessionId.slice(0, 8)}</p></div>
    </aside>
    <section className="content"><header className="topbar"><div><div className="section-label"><i /> AI WORKSPACE</div><h1>Build with an <span className="gradient-text">agent</span><span className="gradient-underline" /></h1></div><div className="health-chip"><i className={health ? "pulse" : ""} /> {health ? `${healthyTools}/${tools.length} tools ready` : "Checking system"}</div></header>
      <AnimatePresence mode="wait">{activeView === "workspace" ? <motion.div key="workspace" initial={reduceMotion ? false : { opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="workspace">
        <section className="hero-card"><div className="hero-copy"><p className="eyebrow">YOUR AI OPERATING SYSTEM</p><h2>From intent to <span className="gradient-text">execution.</span></h2><p>Plan with precision, call safe MCP tools, and return grounded answers—inside one calm, focused workspace.</p><div className="metrics"><div><strong>{tools.length || "—"}</strong><span>Connected tools</span></div><div><strong>∞</strong><span>Context-ready</span></div><div><strong>24/7</strong><span>Local runtime</span></div></div></div><HeroGraphic reduceMotion={Boolean(reduceMotion)} /></section>
        <section className="conversation" aria-label="Conversation"><div className="conversation-title"><div><div className="section-label"><i /> LIVE SESSION</div><h3>Agent conversation</h3></div><button className="ghost-button" onClick={() => { const next = createSessionId(); setSessionId(next); setMessages([initialMessage]); setLatestPdf(null); setAttachedPdf(null); setError(null); }}>New session ↗</button></div><div className="messages">{messages.map((message, index) => <motion.article initial={reduceMotion ? false : { opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className={`message ${message.role}`} key={`${message.role}-${index}`}><span className="avatar">{message.role === "assistant" ? "A" : "Y"}</span><div className="message-body"><MessageContent content={message.content} /></div></motion.article>)}{busy && <article className="message assistant"><span className="avatar">A</span><p className="thinking"><i /><i /><i /></p></article>}</div><form className="composer" onSubmit={submit}><input ref={fileInputRef} className="sr-only" type="file" accept=".pdf,application/pdf" onChange={handlePdfSelect} /><button type="button" className="attach-button" onClick={() => fileInputRef.current?.click()} aria-label="Import a PDF">＋ PDF</button>{attachedPdf && <span className="attachment-chip" title={attachedPdf.name}><span>{attachedPdf.name}</span><button type="button" className="attachment-remove" onClick={() => setAttachedPdf(null)} aria-label="Remove attached PDF">×</button></span>}<label className="sr-only" htmlFor="prompt">Ask your agent</label><textarea id="prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder={attachedPdf ? "Ask about this PDF or send it for analysis…" : "Ask your agent anything…"} rows={1} /><button className="primary-button" disabled={busy || (!prompt.trim() && !attachedPdf)}>{busy ? "Thinking" : "Send"} <span>→</span></button></form><div className="prompt-suggestions">{prompts.map((item) => <button key={item} onClick={() => void submit(undefined, item)}>{item}</button>)}</div>{error && <p className="error" role="alert">{error}</p>}</section>
      </motion.div> : <motion.section key="tools" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="tool-view"><div className="inverted-heading"><div className="dot-grid" /><div className="section-label on-dark"><i /> MCP CAPABILITIES</div><h2>Tools with <span className="gradient-text">guardrails.</span></h2><p>Every capability is discovered, typed, and executed through the platform’s MCP client boundary.</p></div><div className="tool-grid">{tools.map((tool, index) => <motion.article className={index === 0 ? "tool-card featured" : "tool-card"} whileHover={{ y: -5 }} key={tool.name}><div className="tool-icon">{tool.name.slice(0, 1).toUpperCase()}</div><span className="tool-state"><i /> {tool.enabled ? "available" : "disabled"}</span><h3>{tool.name}</h3><p>{tool.description}</p><code>{tool.server_name}/server.py</code></motion.article>)}</div></motion.section>}</AnimatePresence>
      <PdfNotice pdf={latestPdf} />
    </section>
  </main>;
}

function MessageContent({ content }: { content: string }) {
  /** Render the agent's common Markdown subset as safe React elements. */
  const blocks: ReactNode[] = [];
  const lines = content.replace(/\r/g, "").split("\n");
  let paragraph: string[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flushParagraph = () => { if (paragraph.length) { blocks.push(<p key={`p-${blocks.length}`}>{inlineMarkdown(paragraph.join(" "))}</p>); paragraph = []; } };
  const flushList = () => { if (list) { const Tag = list.ordered ? "ol" : "ul"; blocks.push(<Tag key={`list-${blocks.length}`}>{list.items.map((item, index) => <li key={index}>{inlineMarkdown(item)}</li>)}</Tag>); list = null; } };
  lines.forEach((line) => {
    const heading = line.match(/^(#{1,4})\s+(.+)$/); const bullet = line.match(/^\s*[-*]\s+(.+)$/); const numbered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (!line.trim()) { flushParagraph(); flushList(); return; }
    if (heading) { flushParagraph(); flushList(); const Tag = `h${heading[1].length}` as "h1" | "h2" | "h3" | "h4"; blocks.push(<Tag key={`h-${blocks.length}`}>{inlineMarkdown(heading[2])}</Tag>); return; }
    if (bullet || numbered) { flushParagraph(); const ordered = Boolean(numbered); if (!list || list.ordered !== ordered) { flushList(); list = { ordered, items: [] }; } list.items.push((bullet ?? numbered)![1]); return; }
    flushList(); paragraph.push(line.trim());
  });
  flushParagraph(); flushList();
  return <div className="message-body">{blocks}</div>;
}

function PdfNotice({ pdf }: { pdf: PdfArtifact | null }) {
  /** Keep generated reports visible and downloadable after a chat response. */
  if (!pdf) return null;
  return <div className="pdf-notice" role="status"><span>PDF report ready</span><a href={pdf.preview_url} target="_blank" rel="noreferrer">Preview ↗</a><a href={pdf.download_url}>Download ↓</a></div>;
}

function inlineMarkdown(value: string): ReactNode[] {
  /** Support bold, italic, inline code, and links without injecting HTML. */
  const tokens = value.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\[[^\]]+\]\([^\s)]+\))/g).filter(Boolean);
  return tokens.map((token, index) => {
    if (token.startsWith("**") && token.endsWith("**")) return <strong key={index}>{token.slice(2, -2)}</strong>;
    if (token.startsWith("*") && token.endsWith("*")) return <em key={index}>{token.slice(1, -1)}</em>;
    if (token.startsWith("`") && token.endsWith("`")) return <code key={index}>{token.slice(1, -1)}</code>;
    const link = token.match(/^\[([^\]]+)\]\(([^\s)]+)\)$/); if (link) return <a key={index} href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>;
    return <span key={index}>{token}</span>;
  });
}

function HeroGraphic({ reduceMotion }: { reduceMotion: boolean }) { return <div className="hero-graphic" aria-hidden="true"><motion.div className="orbit" animate={reduceMotion ? {} : { rotate: 360 }} transition={{ duration: 60, repeat: Infinity, ease: "linear" }} /><motion.div className="floating-card card-one" animate={reduceMotion ? {} : { y: [-8, 8, -8] }} transition={{ duration: 5, repeat: Infinity, ease: "easeInOut" }}><span>PLAN</span><b>Intent mapped</b></motion.div><motion.div className="floating-card card-two" animate={reduceMotion ? {} : { y: [8, -8, 8] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}><span>MCP</span><b>Tool grounded</b></motion.div><div className="core"><i /><i /><i /></div><div className="corner-accent" /></div> }
export default App;
