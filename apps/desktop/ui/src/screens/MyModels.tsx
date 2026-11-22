import React, { useEffect, useState } from "react";
import { api, fmtNum } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";
import { FoldersPanel } from "./FoldersPanel";

// My Models: the "what do I have and how fast does it run" screen.
// Optimized Performance card shows ONLY measured numbers when they exist —
// otherwise an honest "not optimized yet" state with a one-click path.
export function MyModels({ onNavigate, runtime }: any) {
  const [models, setModels] = useState<any[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ kind: "info" | "warn" | "error"; text: string } | null>(null);

  const refresh = async () => {
    try { setModels(await api.localModels()); } catch { /* */ }
  };
  useEffect(() => { refresh(); const t = setInterval(refresh, 8000); return () => clearInterval(t); }, []);

  const runModel = async (m: any) => {
    setBusy(m.id); setMsg(null);
    try {
      await api.runtimeStop();
      const prof = m.profile;
      const cfg = prof ? JSON.parse(prof.config_json) : null;
      const r = await api.runtimeStart({
        artifact_id: m.id,
        backend_id: prof?.backend_id || "llama.cpp",
        context_tokens: prof?.tested_ctx || 4096,
        ...(cfg || { cpu_moe: !!m.is_moe }),
        gpu_layers: cfg?.gpu_layers ?? null,
      });
      setMsg(r.ok
        ? { kind: "info", text: `${m.file_name} is running on port ${r.port} — open Run / Chat to use it.` }
        : { kind: "error", text: `Start failed: ${r.problems?.join("; ")}` });
    } catch (e: any) { setMsg({ kind: "error", text: e.message }); }
    finally { setBusy(null); refresh(); }
  };

  return (
    <div className="screen">
      <h1>My Models <span className="muted h-sub">pick a model, run it, see its verified performance</span></h1>
      {msg && <Banner kind={msg.kind}>{msg.text}</Banner>}
      <FoldersPanel onChange={refresh} />
      <Btn onClick={() => api.refreshAvailability()} title="mark models from disconnected drives as unavailable">Refresh availability</Btn>
      {!models.length && (
        <Banner kind="info">No models yet — open <b>Find Models</b>, search Hugging Face, and download one.</Banner>
      )}
      {models.map((m) => {
        const prof = m.profile;
        const bench = m.best_benchmark;
        const optimized = prof && prof.decode_tps;
        const running = runtime?.artifact_id === m.id && runtime?.state === "ready";
        return (
          <div key={m.id} className={`card model-card ${running ? "model-running" : ""}`}>
            <div className="model-head">
              <div>
                <div className="model-name">{m.file_name}</div>
                <div className="muted small" title={m.local_path}>
                  {m.arch || "?"}{m.is_moe ? ` · MoE (${m.inspection?.n_experts_active ?? "?"}/${m.inspection?.n_experts ?? "?"} experts)` : ""}
                  {m.size_bytes ? ` · ${(m.size_bytes / 1073741824).toFixed(2)} GiB` : ""}
                  · {m.source === "discovered" ? "discovered in your folders" : m.source === "download" ? "downloaded" : "imported"}
                </div>
              </div>
              <div className="model-actions">
                {m.availability === "missing" && <span className="pill err">UNAVAILABLE (drive/folder disconnected)</span>}
                {running && <StatusPill status="READY" />}
                <Btn kind="primary" onClick={() => runModel(m)} disabled={busy === m.id || !m.present}>
                  {busy === m.id ? "Starting…" : running ? "Restart" : "Run"}
                </Btn>
                {running && <Btn onClick={() => onNavigate("chat")}>Chat →</Btn>}
                <Btn onClick={() => onNavigate("optimize")}>Auto Optimize</Btn>
                {prof && <Btn onClick={() => api.applyProfile(prof.id).then(refresh)} title="load the saved fastest-verified configuration">Restore Best Settings</Btn>}
                <Btn title="open the containing folder in Explorer" onClick={() => api.reveal(m.local_path)}>Show in Folder</Btn>
              </div>
            </div>

            {optimized ? (
              <div className="opt-card">
                <div className="opt-title">Optimized Performance <span className={`prov ${prof.validation_state === "validated" ? "prov-measured" : "prov-est"}`}>
                  {prof.validation_state === "validated" ? "MEASURED · VERIFIED" : "MEASURED · UNVERIFIED"}
                </span></div>
                <div className="opt-grid">
                  <div className="opt-stat"><span className="num">{fmtNum(prof.decode_tps, 1)}</span><span className="lbl">decode tok/s</span></div>
                  <div className="opt-stat"><span className="num">{fmtNum(prof.prefill_tps, 0)}</span><span className="lbl">prefill tok/s</span></div>
                  <div className="opt-stat"><span className="num">{fmtNum(prof.ttft_ms, 0)}</span><span className="lbl">TTFT ms</span></div>
                  <div className="opt-stat"><span className="num">{prof.tested_ctx ? `${(prof.tested_ctx / 1024).toFixed(0)}K` : "—"}</span><span className="lbl">tested context</span></div>
                  <div className="opt-stat"><span className="num">{prof.peak_vram_mib ? fmtNum(prof.peak_vram_mib, 0) : "—"}</span><span className="lbl">VRAM MiB (measured peak)</span></div>
                  <div className="opt-stat"><span className="num">{prof.backend_id}</span><span className="lbl">backend {prof.backend_build ? prof.backend_build : ""}</span></div>
                </div>
                <div className="muted small" style={{ marginTop: 6 }}>
                  Fastest configuration verified on this machine within the search budget — not a theoretical maximum.
                  {bench && prof.decode_tps && bench.decode_tps > prof.decode_tps ? " Newer benchmark rows exist; run Auto Optimize to re-rank." : ""}
                </div>
              </div>
            ) : bench ? (
              <Banner kind="info">
                Benchmarked but not saved as a profile (decode {fmtNum(bench.decode_tps, 1)} tok/s measured) —
                run <b>Auto Optimize</b> to search settings and lock in a configuration.
              </Banner>
            ) : (
              <Banner kind="warn">Not optimized yet — click <b>Auto Optimize</b> to find the best settings for this machine
                (runs a few short benchmarks, a couple of minutes).</Banner>
            )}
            {!m.present && <Banner kind="error">File missing on disk: {m.local_path}</Banner>}
          </div>
        );
      })}
    </div>
  );
}
