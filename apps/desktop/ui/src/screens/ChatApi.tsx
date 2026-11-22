import React, { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";

type Msg = { role: string; content: string; reasoning?: string };

export function ChatApi({ runtime, tel }: any) {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [usage, setUsage] = useState<any>(null);
  const [ttft, setTtft] = useState<number | null>(null);
  const [tps, setTps] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [apiKeyTest, setApiKeyTest] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  const send = async () => {
    if (!input.trim() || streaming) return;
    const userMsg: Msg = { role: "user", content: input };
    const history = [...msgs, userMsg];
    setMsgs([...history, { role: "assistant", content: "" }]);
    setInput(""); setStreaming(true); setErr(null); setTtft(null); setTps(null);
    const t0 = performance.now();
    let firstToken: number | null = null;
    let n = 0;
    abort.current = new AbortController();
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history, stream: true, temperature: 0.7 }),
        signal: abort.current.signal,
      });
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let acc = "";
      let reasoningAcc = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          try {
            const obj = JSON.parse(data);
            const d = obj.choices?.[0]?.delta || {};
            if (d.reasoning_content) reasoningAcc += d.reasoning_content;
            if (d.content) {
              if (firstToken === null) firstToken = performance.now() - t0;
              acc += d.content;
              n++;
              setMsgs([...history, { role: "assistant", content: acc, reasoning: reasoningAcc }]);
            }
            if (obj.usage) setUsage(obj.usage);
          } catch { /* partial frame */ }
        }
      }
      setMsgs([...history, { role: "assistant", content: acc, reasoning: reasoningAcc }]);
      if (firstToken !== null) {
        setTtft(firstToken);
        const dt = (performance.now() - t0 - firstToken) / 1000;
        setTps(n > 1 && dt > 0 ? (n - 1) / dt : null);
      }
    } catch (e: any) {
      if (e.name !== "AbortError") setErr(e.message);
    } finally { setStreaming(false); }
  };

  const stop = () => abort.current?.abort();

  const testApi = async () => {
    try {
      const r = await fetch("/v1/models");
      const j = await r.json();
      setApiKeyTest(j.data?.length ? `OK — ${j.data.length} model(s) exposed; endpoint: ${location.origin}/v1` : j.note || "no model loaded");
    } catch (e: any) { setApiKeyTest(`failed: ${e.message}`); }
  };

  return (
    <div className="screen">
      <h1>Chat &amp; API <span className="muted h-sub">OpenAI-compatible loopback endpoint</span></h1>
      {runtime?.state !== "ready" && <Banner kind="warn">No model loaded — start one in Configuration Lab first.</Banner>}
      <div className="chat-wrap card">
        <div className="chat-scroll">
          {msgs.length === 0 && <p className="muted">Messages stream from the real backend. Token counts, TTFT and decode TPS below are measured, not estimated.</p>}
          {msgs.map((m, i) => (
            <div key={i} className={`msg msg-${m.role}`}>
              <div className="msg-role">{m.role}</div>
              {m.reasoning ? <details className="msg-reasoning"><summary>reasoning trace</summary><pre>{m.reasoning}</pre></details> : null}
              <div className="msg-body">{m.content || (streaming && i === msgs.length - 1 ? "…" : "")}</div>
            </div>
          ))}
        </div>
        <div className="chat-input">
          <input value={input} onChange={(e) => setInput(e.target.value)}
                 onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && send()}
                 placeholder={runtime?.state === "ready" ? "Type a message…" : "Load a model first"} disabled={runtime?.state !== "ready"} />
          {streaming ? <Btn kind="danger" onClick={stop}>Stop</Btn> : <Btn kind="primary" onClick={send} disabled={runtime?.state !== "ready"}>Send</Btn>}
        </div>
        <div className="chat-stats">
          <Row k="TTFT (measured, this reply)">{ttft != null ? `${ttft.toFixed(0)} ms` : "—"}</Row>
          <Row k="Decode TPS (measured, this reply)">{tps != null ? `${tps.toFixed(1)} tok/s` : "—"}</Row>
          <Row k="Usage">{usage ? `prompt ${usage.prompt_tokens} · completion ${usage.completion_tokens}` : "—"}</Row>
        </div>
      </div>
      <div className="card">
        <h2>API</h2>
        <Row k="Endpoint">{location.origin}/v1 <Btn onClick={testApi}>Test connection</Btn></Row>
        <Row k="Status">{apiKeyTest || "—"}</Row>
        <Row k="Binding">127.0.0.1 only — network exposure requires explicit opt-in + authentication</Row>
        <pre className="logs">{`curl ${location.origin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"hello"}]}'`}</pre>
      </div>
    </div>
  );
}
