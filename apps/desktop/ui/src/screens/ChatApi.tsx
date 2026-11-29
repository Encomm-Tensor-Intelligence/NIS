import React, { useEffect, useRef, useState } from "react";
import { api, errMsg, fmtNum, fmtTokens, runnable, usePoll } from "../api";
import { Banner, Btn, Prov, Row, Stat, StatusPill } from "../components";

type Msg = { role: string; content: string; reasoning?: string };
type Live = { tps: number | null; ttft: number | null };

// Phase 15 B3 — the context lengths offered when starting a model without saved settings.
// Large lengths are listed even when they will be slow: the warning is advice, not a limit.
const CTX_CHOICES = [4096, 8192, 16384, 32768, 65536, 131072, 262144];

async function readError(r: Response): Promise<string> {
  let msg = `HTTP ${r.status}`;
  try { const b = await r.json(); msg = b?.error?.message || b?.detail || msg; } catch { /* keep status */ }
  return msg;
}

export function ChatApi({ selectedModel, onNavigate, runtime }: any) {
  // Phase 22: model residency policy + visible loading progress. The elapsed timer
  // reads the runtime's own uptime while loading, so the user sees it is working.
  const [, setTick] = useState(0);
  useEffect(() => {
    if (runtime?.state !== "loading" && runtime?.state !== "starting") return;
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [runtime?.state]);
  const residency = usePoll<any>(() => api.residency(), 20000);
  const setResidency = async (policy: string) => {
    try { await api.setSettings({ model_residency: policy }); setTick((t) => t + 1); } catch { /* settings stay */ }
  };
  const models = runnable(usePoll<any[]>(() => api.localModels(), 8000));
  const runningId: string | null = runtime?.artifact_id ?? null;
  const ready = runtime?.state === "ready";
  const [modelId, setModelId] = useState(selectedModel || runningId || "");
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [sampling, setSampling] = useState({ temperature: 0.7, maxTokens: 1024, system: "" });
  const [live, setLive] = useState<Live>({ tps: null, ttft: null });
  const [last, setLast] = useState<any>(null);
  const [apiTest, setApiTest] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => { if (selectedModel) setModelId(selectedModel); }, [selectedModel]);
  // Follow whatever model is actually loaded (it may have been started from another screen).
  useEffect(() => { if (runningId) setModelId(runningId); }, [runningId]);
  useEffect(() => { setMsgs([]); setLast(null); setLive({ tps: null, ttft: null }); }, [runningId]);
  useEffect(() => {
    if (!models.length) return;
    if (!models.find((m: any) => m.id === modelId && m.present)?.present) {
      const first = models.find((m: any) => m.present);
      if (first) setModelId(first.id);
    }
  }, [models, modelId]);

  const model = models.find((m: any) => m.id === modelId);
  const runningModel = models.find((m: any) => m.id === runningId);
  const shownModel = runningModel || model;
  const owner: string | null = runtime?.blocked_by ?? null;

  // Phase 15 B6 — the selected context propagates into Run: it starts from the model's
  // predicted context, and the user can raise it. Slow choices warn; nothing is blocked.
  const [startCtx, setStartCtx] = useState(8192);
  useEffect(() => {
    if (model?.profile?.tested_ctx) setStartCtx(model.profile.tested_ctx);
    else if (model?.predicted?.context_tokens) setStartCtx(model.predicted.context_tokens);
    else if (model?.inspection?.context_train) setStartCtx(Math.min(model.inspection.context_train, 8192) || 8192);
  }, [model?.id, model?.profile?.id]);
  const trainedCtx = model?.inspection?.context_train;
  const beyondTrained = !!(trainedCtx && startCtx > trainedCtx);
  const ctxAdvice = startCtx >= 65536
    ? "Large context may significantly reduce inference speed on this computer."
    : beyondTrained
      ? `Beyond the trained context (${fmtTokens(trainedCtx)}): experimental — quality past the trained range is not guaranteed.`
      : null;

  const runModel = async () => {
    if (!model) return;
    setErr(null); setNotice(null); setStarting(true); setLast(null);
    try {
      if (model.profile) {
        // Verified settings for this model on this computer, if Auto Optimize has been run.
        await api.applyProfile(model.profile.id);
        setNotice(`Running with its saved best settings (decode ${fmtNum(model.profile.decode_tps, 1)} tok/s when measured on ${fmtTokens(model.profile.tested_ctx)} context).`);
      } else {
        await api.runtimeStart({
          artifact_id: model.id,
          backend_id: model.artifact_kind === "ninfer" ? "ninfer" : "llama.cpp",
          context_tokens: startCtx,
          gpu_layers: null, // automatic placement: the engine decides what fits
        });
        setNotice(`Running with the engine's automatic placement at ${fmtTokens(startCtx)} context. Auto Optimize can usually find faster settings.`);
      }
    } catch (e) { setErr(errMsg(e)); } finally { setStarting(false); }
  };

  const stopModel = async () => {
    setStopping(true); setErr(null);
    try { await api.runtimeStop(); setNotice("Model unloaded."); } catch (e) { setErr(errMsg(e)); } finally { setStopping(false); }
  };

  const send = async () => {
    if (!input.trim() || streaming || !ready) return;
    const system = sampling.system.trim() ? [{ role: "system", content: sampling.system.trim() }] : [];
    const history = [...msgs, { role: "user", content: input }];
    setMsgs([...history, { role: "assistant", content: "" }]);
    setInput(""); setStreaming(true); setErr(null); setNotice(null); setLast(null); setLive({ tps: null, ttft: null });
    const t0 = performance.now();
    let first: number | null = null, pieces = 0, acc = "", reasoning = "";
    let usage: any = null, timings: any = null, finish: string | null = null;
    const controller = new AbortController();
    abort.current = controller;
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [...system, ...history], stream: true,
          temperature: sampling.temperature, max_tokens: sampling.maxTokens,
          stream_options: { include_usage: true },
        }),
        signal: controller.signal,
      });
      if (!r.ok || !r.body) throw new Error(await readError(r));
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let stopped = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") { stopped = true; continue; }
          let obj: any;
          try { obj = JSON.parse(data); } catch { continue; }  // partial frame
          if (obj.error) throw new Error(obj.error.message || JSON.stringify(obj.error));
          if (obj.usage) usage = obj.usage;
          if (obj.timings) timings = obj.timings;
          const d = obj.choices?.[0]?.delta || {};
          if (obj.choices?.[0]?.finish_reason) finish = obj.choices[0].finish_reason;
          if (d.reasoning_content) reasoning += d.reasoning_content;
          if (d.content) {
            acc += d.content;
            pieces += 1;
            const now = performance.now();
            if (first === null) first = now;
            setLive({
              ttft: first - t0,
              tps: pieces > 1 ? ((pieces - 1) * 1000) / (now - first) : null,
            });
          }
          if (d.content || d.reasoning_content) {
            setMsgs([...history, { role: "assistant", content: acc, reasoning }]);
          }
        }
      }
      const tEnd = performance.now();
      setMsgs([...history, { role: "assistant", content: acc, reasoning }]);
      if (first === null) {
        setErr("The model produced no visible text. It may have spent the whole reply budget on reasoning — raise Max reply tokens or lower Temperature.");
      } else {
        setLast({
          ttft: first - t0,
          tps: pieces > 1 ? ((pieces - 1) * 1000) / (tEnd - first) : null,
          pieces, usage, timings, finish, stopped,
          total_s: (tEnd - t0) / 1000,
        });
      }
    } catch (e: any) {
      if (e?.name !== "AbortError") setErr(errMsg(e, "The reply failed"));
    } finally { setStreaming(false); abort.current = null; }
  };

  const testApi = async () => {
    try {
      const r = await fetch("/v1/models");
      const j = await r.json();
      setApiTest(j.data?.length ? `OK — endpoint ${location.origin}/v1, model "${j.data[0]?.meta?.model || "active"}"` : (j.note || j.detail || "no model loaded"));
    } catch (e) { setApiTest(`failed: ${errMsg(e)}`); }
  };

  // What the engine itself reported for the latest request (from its log), when available.
  const engine = runtime?.backend_last_request;
  const engineStats = timingsOrEngine(last?.timings, engine, last);
  const draft = engine?.draft;
  const ctxCapacity = runtime?.applied_config?.context_tokens;
  const usedTokens = (last?.usage?.prompt_tokens != null) ? last.usage.prompt_tokens + (last.usage.completion_tokens || 0) : null;
  const shownTps = streaming ? live.tps : last?.tps;
  const shownTtft = streaming ? live.ttft : last?.ttft;

  return (
    <div className="screen">
      <h1>Run / Chat <span className="muted h-sub">streams from the model running on this computer</span></h1>
      {err && <Banner kind="error">{err}</Banner>}
      {notice && <Banner kind="info">{notice}</Banner>}
      {owner && <Banner kind="warn">Chat is paused while {owner}.</Banner>}
      {runtime?.placement_verification?.checks?.context?.match === false && (
        <Banner kind="warn">{runtime.placement_verification.checks.context.note}</Banner>
      )}
      {runtime?.placement_verification?.checks?.experts_on_host?.applied === false && (
        <Banner kind="warn">{runtime.placement_verification.checks.experts_on_host.note}</Banner>
      )}

      <div className="card">
        <Row k="Model">
          <select value={modelId} onChange={(e) => setModelId(e.target.value)} aria-label="Model">
            {models.filter((m: any) => m.present).map((m: any) => (
              <option key={m.id} value={m.id}>{m.file_name}{m.profile ? " · optimized" : ""}</option>
            ))}
          </select>
          <StatusPill status={runtime?.state} />
          {(runtime?.state === "loading" || runtime?.state === "starting") &&
            <span className="muted small">
              {runtime?.loading_progress?.elapsed_s
                ? `loading… ${Math.floor(runtime.loading_progress.elapsed_s / 60)}m ${runtime.loading_progress.elapsed_s % 60}s (engine-reported)`
                : runtime?.uptime_s ? `loading… ${Math.floor(runtime.uptime_s / 60)}m ${Math.floor(runtime.uptime_s % 60)}s elapsed` : "loading…"}
              {runtime?.backend_id ? ` (${runtime.backend_id})` : ""}
            </span>}
          {runtime?.cold_start_note && (runtime?.state === "loading") &&
            <Banner kind="info">{runtime.cold_start_note}</Banner>}
          {runtime?.state === "ready" && runtime?.model_loaded === false &&
            <span className="muted small">unloaded — the model reloads automatically on your first message</span>}
          {shownModel && <span className="muted small">{shownModel.inspection?.arch}{shownModel.profile ? ` · measured decode ${fmtNum(shownModel.profile.decode_tps, 1)} tok/s` : " · not optimized yet"}</span>}
        </Row>
        <div className="toolbar">
          <Btn kind="primary" onClick={runModel} disabled={!model || starting || !!owner || (ready && runningId === model?.id)}>
            {starting ? "Loading…" : ready && runningId === model?.id ? "Loaded" : (model?.profile ? "Run with best settings" : "Run")}
          </Btn>
          {ready && <Btn onClick={stopModel} disabled={stopping || !!owner}>{stopping ? "Stopping…" : "Unload model"}</Btn>}
          {ready && (
            <label className="muted small" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              Keep loaded
              <input type="checkbox" checked={(residency?.policy || "until_stopped") === "until_stopped"}
                     disabled={!!owner}
                     onChange={(e) => setResidency(e.target.checked ? "until_stopped" : "unload_after_idle")}
                     aria-label="Keep the model loaded until I unload it" />
              <span title={(residency?.policy || "until_stopped") === "until_stopped"
                ? "The model stays ready until you press Unload."
                : `The model unloads itself automatically after ${residency?.idle_unload_minutes ?? 10} minutes with no requests.`}>
                {runtime?.applied_config?.residency_unload_s
                  ? `· auto-unload after ${Math.round((runtime.applied_config.residency_unload_s || 0) / 60)} min idle (set at launch)`
                  : residency?.policy === "unload_after_idle" && residency?.idle_s != null
                  ? `· auto-unload after ${residency.idle_unload_minutes} min idle (quiet ${Math.floor(residency.idle_s / 60)}m so far)`
                  : residency?.policy === "unload_after_idle"
                  ? `· auto-unload after ${residency?.idle_unload_minutes ?? 10} min idle — applies at the next Run`
                  : "· stays ready until you unload it"}
              </span>
            </label>)}
          {model && !model.profile && <Btn onClick={() => onNavigate("optimize", model.id)}>Auto Optimize this model</Btn>}
          {models.length === 0 && <Btn onClick={() => onNavigate("discover")}>Find a model</Btn>}
        </div>
        {model && !model.profile && (
          <Row k="Context capacity">
            <select value={startCtx} onChange={(e) => setStartCtx(+e.target.value)} aria-label="Context capacity for this run"
                    disabled={starting || !!owner}>
              {(CTX_CHOICES.includes(startCtx) ? CTX_CHOICES : [...CTX_CHOICES, startCtx].sort((a, b) => a - b)).map((c) => (
                <option key={c} value={c}>{fmtTokens(c)} tokens{trainedCtx && c > trainedCtx ? " · experimental" : c >= 65536 ? " · slow" : ""}</option>
              ))}
            </select>
            <span className="muted small" style={{ marginLeft: 8 }}>
              {trainedCtx ? `trained for ${fmtTokens(trainedCtx)}` : "speed follows how much of it is filled"}
            </span>
          </Row>
        )}
        {ctxAdvice && model && !model.profile && <Banner kind="warn">{ctxAdvice} You can still run it — this is advice, not a limit.</Banner>}
        {!ready && !owner && models.length > 0 &&
          <p className="muted small" style={{ marginBottom: 0 }}>Choose a model and select Run. Loading can take from a few seconds to a minute.</p>}
        {ready && runtime?.load_s != null && <p className="muted small" style={{ marginBottom: 0 }}>Loaded in {fmtNum(runtime.load_s, 1)} s on {runtime.backend_id}{runtime.measured_placement?.offloaded_layers != null ? ` · ${runtime.measured_placement.offloaded_layers} of ${runtime.measured_placement.layer_total} layers on the GPU` : ""}.</p>}
      </div>

      <div className="chat-wrap card">
        <div className="chat-scroll" aria-live="polite">
          {msgs.length === 0 && <p className="muted">
            {ready ? "Type a message. Speed numbers below are measured while the model answers." : "Load a model to start chatting. Nothing is sent to the internet."}
          </p>}
          {msgs.map((m, i) => (
            <div key={i} className={`msg msg-${m.role}`}>
              <div className="msg-role">{m.role === "assistant" ? (runningModel?.inspection?.model_name || "assistant") : m.role}</div>
              {m.reasoning ? <details className="msg-reasoning"><summary>reasoning ({m.reasoning.length} characters)</summary><pre>{m.reasoning}</pre></details> : null}
              <div className="msg-body">{m.content || (streaming && i === msgs.length - 1 ? (m.reasoning ? "thinking…" : "…") : "")}</div>
            </div>
          ))}
        </div>
        <div className="chat-input">
          <input value={input} onChange={(e) => setInput(e.target.value)} aria-label="Message"
                 onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) send(); }}
                 placeholder={ready ? (owner ? "Chat is paused while NIS is measuring" : "Type a message…") : "Load a model first"}
                 disabled={!ready || !!owner} />
          {streaming ? <Btn kind="danger" onClick={() => abort.current?.abort()}>Stop</Btn>
            : <Btn kind="primary" onClick={send} disabled={!ready || !!owner || !input.trim()}>Send</Btn>}
        </div>
        <div className="chat-stats">
          <div className="stat-row">
            <Stat value={shownTtft != null ? fmtNum(shownTtft, 0) : "—"} label="first token ms" prov={shownTtft != null ? "MEASURED (timed here)" : undefined} />
            <Stat value={shownTps != null ? fmtNum(shownTps, 1) : "—"} label="generation tok/s" prov={shownTps != null ? "MEASURED (timed here)" : undefined}
                  hint={streaming ? "updating as tokens arrive" : "one streamed piece counted as one token"} />
            <Stat value={engineStats?.decode_tps != null ? fmtNum(engineStats.decode_tps, 1) : "—"} label="engine-reported tok/s" prov={engineStats?.decode_tps != null ? "MEASURED (engine log)" : undefined}
                  hint={draft ? `draft accepted ${draft.accepted}/${draft.proposed} (${fmtNum(draft.acceptance_pct, 0)}%)` : undefined} />
            <Stat value={engineStats?.prefill_tps != null ? fmtNum(engineStats.prefill_tps, 0) : "—"} label="prompt read tok/s" prov={engineStats?.prefill_tps != null ? "MEASURED (engine log)" : undefined} />
          </div>
          <Row k="Context used">
            {usedTokens != null ? `${fmtNum(usedTokens, 0)}${ctxCapacity ? ` of ${fmtTokens(ctxCapacity)} tokens (${fmtNum((100 * usedTokens) / ctxCapacity, 1)}%)` : ""}` : "—"}
            {" "}{last?.finish === "length" && <span className="pill warn" title="The reply stopped because it reached Max reply tokens">hit reply limit</span>}
          </Row>
          <Row k="Last reply">
            {last ? <span className="small">{last.usage?.completion_tokens != null ? `${fmtNum(last.usage.completion_tokens, 0)} tokens (engine count)` : `${last.pieces} streamed pieces`} in {fmtNum(last.total_s, 1)} s{last.stopped ? "" : " (stream ended early)"}</span> : <span className="muted small">no reply yet</span>}
          </Row>
          <Row k="Speed source"><span className="muted small">"timed here" counts streamed pieces between the first and last token; "engine log" is what the engine itself reported for this request.</span></Row>
        </div>
      </div>

      <details className="card">
        <summary className="muted">Reply settings</summary>
        <Row k="Temperature"><input type="range" min={0} max={2} step={0.05} value={sampling.temperature} aria-label="Temperature"
                                    onChange={(e) => setSampling({ ...sampling, temperature: +e.target.value })} /><b>&nbsp;{sampling.temperature.toFixed(2)}</b>
          <span className="muted small">&nbsp;lower is more focused, higher is more varied</span></Row>
        <Row k="Max reply tokens"><input type="number" min={16} max={16384} step={16} value={sampling.maxTokens} aria-label="Max reply tokens"
                                          onChange={(e) => setSampling({ ...sampling, maxTokens: Math.max(16, +e.target.value || 16) })} />
          <span className="muted small">reasoning models use part of this budget on thinking</span></Row>
        <Row k="System prompt"><textarea rows={2} style={{ flex: 1 }} value={sampling.system} aria-label="System prompt" placeholder="(none)"
                                          onChange={(e) => setSampling({ ...sampling, system: e.target.value })} /></Row>
        <Btn onClick={() => { setMsgs([]); setLast(null); setNotice(null); }}>Start a new conversation</Btn>
      </details>

      <div className="card">
        <h2>Use this model from other apps</h2>
        <Row k="Endpoint"><span className="mono">{location.origin}/v1</span> <Btn onClick={testApi}>Test connection</Btn></Row>
        <Row k="Status">{apiTest || "—"}</Row>
        <Row k="Access"><span className="muted small">This computer only (127.0.0.1). Exposing it to a network requires a future, opt-in server mode.</span></Row>
        <pre className="logs">{`curl ${location.origin}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"hello"}]}'`}</pre>
      </div>
    </div>
  );
}

type EngineStats = { prefill_tps: number | null; decode_tps: number | null; total_ms: number | null };

/** Prefer the timings that arrived with the reply; fall back to the engine's log line. */
function timingsOrEngine(timings: any, engine: any, last: any): EngineStats | null {
  if (last === null) return null;                       // nothing answered yet: do not show an older request
  if (timings && (timings.predicted_per_second != null || timings.prompt_per_second != null)) {
    return {
      prefill_tps: timings.prompt_per_second ?? null,
      decode_tps: timings.predicted_per_second ?? null,
      total_ms: timings.prompt_ms != null && timings.predicted_ms != null ? timings.prompt_ms + timings.predicted_ms : null,
    };
  }
  if (engine && (engine.decode_tps != null || engine.prefill_tps != null)) {
    return { prefill_tps: engine.prefill_tps ?? null, decode_tps: engine.decode_tps ?? null, total_ms: engine.total_ms ?? null };
  }
  return null;
}
