import { FormEvent, ReactNode, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { api } from "./api";
import type { Conversation, HealthData, Tool } from "./types";

const sessionId = crypto.randomUUID();
const prompts = ["Explain how the MCP layer works", "Search for the latest Model Context Protocol information", "Analyze the benefits of dependency injection"];

function App() {
  const reduceMotion = useReducedMotion();
  const [messages, setMessages] = useState<Conversation[]>([{ role: "assistant", content: "I’m ready. Ask me to reason, search, inspect, or analyze." }]);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthData | null>(null);
  const [tools, setTools] = useState<Tool[]>([]);
  const [activeView, setActiveView] = useState<"workspace" | "tools">("workspace");
  useEffect(() => { void Promise.all([api.health(), api.tools()]).then(([h, t]) => { setHealth(h.data); setTools(t.data); }).catch(() => setError("Backend is offline. Start the API to connect your agent.")); }, []);
  const healthyTools = useMemo(() => health?.mcp.tools.filter((tool) => tool.status === "healthy").length ?? 0, [health]);
  const submit = async (event?: FormEvent, sample?: string) => {
    event?.preventDefault(); const message = (sample ?? prompt).trim(); if (!message || busy) return;
    setError(null); setMessages((current) => [...current, { role: "user", content: message }]); setPrompt(""); setBusy(true);
    try { const result = await api.chat(message, sessionId); setMessages((current) => [...current, { role: "assistant", content: result.data.message }]); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "The request failed."); }
    finally { setBusy(false); }
  };
  return <main className="shell">
    <aside className="sidebar"><a className="brand" href="#workspace"><span className="brand-mark">A</span><span>Agent<span className="gradient-text">OS</span></span></a>
      <nav aria-label="Primary navigation"><button className={activeView === "workspace" ? "nav-item active" : "nav-item"} onClick={() => setActiveView("workspace")}><span>◈</span> Workspace</button><button className={activeView === "tools" ? "nav-item active" : "nav-item"} onClick={() => setActiveView("tools")}><span>⌘</span> Tool registry <b>{tools.length}</b></button></nav>
      <div className="sidebar-footer"><div className="live-status"><i /> <span>{health ? "Backend connected" : "Connecting…"}</span></div><p>Local-first agent runtime<br />Session · {sessionId.slice(0, 8)}</p></div>
    </aside>
    <section className="content"><header className="topbar"><div><div className="section-label"><i /> AI WORKSPACE</div><h1>Build with an <span className="gradient-text">agent</span><span className="gradient-underline" /></h1></div><div className="health-chip"><i className={health ? "pulse" : ""} /> {health ? `${healthyTools}/${tools.length} tools ready` : "Checking system"}</div></header>
      <AnimatePresence mode="wait">{activeView === "workspace" ? <motion.div key="workspace" initial={reduceMotion ? false : { opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="workspace">
        <section className="hero-card"><div className="hero-copy"><p className="eyebrow">YOUR AI OPERATING SYSTEM</p><h2>From intent to <span className="gradient-text">execution.</span></h2><p>Plan with precision, call safe MCP tools, and return grounded answers—inside one calm, focused workspace.</p><div className="metrics"><div><strong>{tools.length || "—"}</strong><span>Connected tools</span></div><div><strong>∞</strong><span>Context-ready</span></div><div><strong>24/7</strong><span>Local runtime</span></div></div></div><HeroGraphic reduceMotion={Boolean(reduceMotion)} /></section>
        <section className="conversation" aria-label="Conversation"><div className="conversation-title"><div><div className="section-label"><i /> LIVE SESSION</div><h3>Agent conversation</h3></div><button className="ghost-button" onClick={() => setMessages([{ role: "assistant", content: "Fresh context. What would you like to achieve?" }])}>New session ↗</button></div><div className="messages">{messages.map((message, index) => <motion.article initial={reduceMotion ? false : { opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className={`message ${message.role}`} key={`${message.role}-${index}`}><span className="avatar">{message.role === "assistant" ? "A" : "Y"}</span><div className="message-body"><MessageContent content={message.content} /></div></motion.article>)}{busy && <article className="message assistant"><span className="avatar">A</span><p className="thinking"><i /><i /><i /></p></article>}</div><form className="composer" onSubmit={submit}><label className="sr-only" htmlFor="prompt">Ask your agent</label><textarea id="prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="Ask your agent anything…" rows={1} /><button className="primary-button" disabled={busy || !prompt.trim()}>{busy ? "Thinking" : "Send"} <span>→</span></button></form><div className="prompt-suggestions">{prompts.map((item) => <button key={item} onClick={() => void submit(undefined, item)}>{item}</button>)}</div>{error && <p className="error" role="alert">{error}</p>}</section>
      </motion.div> : <motion.section key="tools" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} className="tool-view"><div className="inverted-heading"><div className="dot-grid" /><div className="section-label on-dark"><i /> MCP CAPABILITIES</div><h2>Tools with <span className="gradient-text">guardrails.</span></h2><p>Every capability is discovered, typed, and executed through the platform’s MCP client boundary.</p></div><div className="tool-grid">{tools.map((tool, index) => <motion.article className={index === 0 ? "tool-card featured" : "tool-card"} whileHover={{ y: -5 }} key={tool.name}><div className="tool-icon">{tool.name.slice(0, 1).toUpperCase()}</div><span className="tool-state"><i /> {tool.enabled ? "available" : "disabled"}</span><h3>{tool.name}</h3><p>{tool.description}</p><code>{tool.server_name}/server.py</code></motion.article>)}</div></motion.section>}</AnimatePresence>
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
