import React, { useState } from "react";
import { accessories, api, buildLabel, errMsg, fmtBytes, fmtNum, fmtTokens, runnable, usePoll } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";
import { bandText, verdictPill } from "../preflight";
import { FoldersPanel } from "./FoldersPanel";

type Note = { kind: "info" | "warn" | "error"; text: string };

// My Models: "what do I have, will it run here, and how fast is it really".
//
// Two different things are kept apart on purpose: BEST PREDICTED is what NIS expected
// before the model was downloaded (an estimate); BEST VERIFIED is what Auto Optimize
// measured here. They never share a label, and the measured one always wins.
export function MyModels({ onNavigate, onRestoreBest, runtime }: any) {
  const [provider, setProvider] = useState("");
  const [query, setQuery] = useState("");
  const [includeMissing, setIncludeMissing] = useState(false);
  const [revision, refresh] = useState(0);
  const allModels = usePoll<any[]>(() => api.localModels(), 8000, true, revision) || [];
  const models = runnable(allModels);
  const foundAccessories = accessories(allModels).filter(m => includeMissing || m.present);
  const visible = models.filter(m => (includeMissing || m.present) &&
    (!provider || ["SUPPORTED_UNTESTED","VERIFIED_LOCALLY"].includes(m.compat?.[provider]?.status)) &&
    [m.file_name, m.inspection?.model_name, m.inspection?.arch].join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  const count = models.filter(m => m.present).length;
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<Note | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<string | null>(null);
  const owner: string | null = runtime?.blocked_by ?? null;

  const runModel = async (m: any) => {
    setBusy(m.id); setMsg(null);
    try {
      if (m.profile) {
        await api.applyProfile(m.profile.id);
        setMsg({ kind: "info", text: `${m.file_name} is running with its saved best settings — open Run / Chat to use it.` });
      } else {
        await api.runtimeStart({
          artifact_id: m.id, backend_id: m.artifact_kind === "ninfer" ? "ninfer" : m.compat?.strata?.status==="SUPPORTED_UNTESTED" && m.compat?.["llama.cpp"]?.status==="INCOMPATIBLE" ? "strata" : "llama.cpp",
          context_tokens: 4096, gpu_layers: null,
        });
        setMsg({ kind: "info", text: `${m.file_name} is running with the engine's automatic placement. Auto Optimize can usually find faster settings.` });
      }
    } catch (e) { setMsg({ kind: "error", text: errMsg(e) }); } finally { setBusy(null); }
  };

  const restoreBest = async (m: any) => {
    try { onRestoreBest(m.profile.id); } catch (e) { setMsg({ kind: "error", text: errMsg(e) }); }
  };

  const remove = async (m: any) => {
    setBusy(m.id);
    try {
      await api.removeModel(m.id); refresh(v => v + 1);
      setMsg({ kind: "info", text: `${m.file_name} was removed from the library. The file itself was not deleted.` });
    } catch (e) { setMsg({ kind: "error", text: errMsg(e) }); } finally { setConfirmRemove(null); setBusy(null); }
  };

  return (
    <div className="screen">
      <h1>My Models <span className="muted h-sub">the models on this computer, and how fast they really run</span></h1>
      {msg && <Banner kind={msg.kind}>{msg.text}</Banner>}
      <FoldersPanel onChange={() => refresh(v => v + 1)} />
      <div className="library-tools">
        <input type="search" aria-label="Filter models" placeholder="Search name or architecture" value={query} onChange={e=>setQuery(e.target.value)}/>
        <select value={provider} onChange={e=>setProvider(e.target.value)} aria-label="Filter by compatible engine">
          <option value="">All engines</option><option value="strata">Strata</option><option value="llama.cpp">llama.cpp</option><option value="ninfer">NInfer</option>
        </select>
        <strong>{visible.length} shown · {count} local</strong>
        <label><input type="checkbox" checked={includeMissing} onChange={e => setIncludeMissing(e.target.checked)}/> Include missing ({models.length-count})</label>
        <Btn onClick={() => api.refreshAvailability().then(()=>refresh(v => v+1)).catch((e) => setMsg({ kind: "error", text: errMsg(e) }))}
           title="Re-check whether models on disconnected drives are back">Check drives</Btn>
      </div>
      {!visible.length && models.length > 0 && <Banner kind="info">{query || provider ? "No matching models." : "No files available. Check your drives or add a model folder."}</Banner>}

      {models.length === 0 && (
        <Banner kind={foundAccessories.length ? "info" : "warn"}>
          {foundAccessories.length
            ? "No runnable models in your library yet. The files found so far are vision projectors (listed below), which are used beside a model rather than run on their own."
            : <>No models yet. <Btn onClick={() => onNavigate("discover")}>Find a model</Btn> to download, or add a folder where you already keep models above.</>}
        </Banner>
      )}

      {visible.map((m: any) => {
        const prof = m.profile;
        const bench = m.best_benchmark;
        const running = runtime?.artifact_id === m.id && runtime?.state === "ready";
        const insp = m.inspection || {};
        return (
          <div key={m.id} className={`card model-card ${running ? "model-running" : ""}`}>
            <div className="model-head">
              <div>
                <div className="model-name">{insp.model_name && insp.model_name !== m.file_name ? `${insp.model_name}` : m.file_name}</div>
                <div className="muted small" title={m.local_path}>
                  {insp.model_name && insp.model_name !== m.file_name ? `${m.file_name} · ` : ""}
                  {insp.arch || "unknown format"}
                  {insp.n_experts ? ` · ${insp.n_experts} experts (${insp.n_experts_active || "?"} active per token)` : ""}
                  {m.size_bytes ? ` · ${fmtBytes(m.size_bytes)}` : ""}
                  {m.shard_count > 1 ? ` in ${m.shard_count} files` : ""}
                  {" · "}{m.source === "discovered" ? "found in your folders" : m.source === "download" ? "downloaded" : "added by you"}
                </div>
              </div>
              <div className="model-actions">
                {m.availability === "missing" && <StatusPill status="MISSING" title={m.local_path} />}
                {running && <StatusPill status="READY" />}
                <Btn kind="primary" onClick={() => runModel(m)} disabled={busy === m.id || !m.present || !!owner || (m.compat?.["llama.cpp"]?.status==="INCOMPATIBLE" && m.compat?.strata?.status!=="SUPPORTED_UNTESTED" && m.artifact_kind!=="ninfer")}>
                  {busy === m.id ? "Loading…" : running ? "Restart" : prof ? "Run with best settings" : "Run"}
                </Btn>
                {running && <Btn onClick={() => onNavigate("chat", m.id)}>Chat</Btn>}
                <Btn onClick={() => onNavigate("optimize", m.id)} disabled={!m.present}>Auto Optimize</Btn>
                {prof && <Btn onClick={() => restoreBest(m)} title="Put the saved best settings into Advanced Settings">Restore Best Settings</Btn>}
                <Btn onClick={() => api.reveal(m.local_path).catch((e) => setMsg({ kind: "error", text: errMsg(e) }))} disabled={!m.present}
                     title="Open the folder that contains this file">Show in Folder</Btn>
                {confirmRemove === m.id ? (
                  <>
                    <Btn kind="danger" onClick={() => remove(m)} disabled={busy === m.id}>Remove from library</Btn>
                    <Btn onClick={() => setConfirmRemove(null)}>Keep</Btn>
                  </>
                ) : (
                  <Btn onClick={() => setConfirmRemove(m.id)} title="Forget this model in NIS. The file is never deleted.">Remove</Btn>
                )}
              </div>
            </div>
            {confirmRemove === m.id && <Banner kind="warn">Remove <b>{m.file_name}</b> from the library? NIS forgets the entry and its settings; the file on disk stays where it is.</Banner>}

            {m.present && m.compat && Object.keys(m.compat).length > 0 && (
              <Row k="Works with">
                {Object.entries(m.compat).map(([id, c]: [string, any]) => (
                  <span key={id} className="chip" title={c.reason}>
                    <span className="small">{id}</span> <StatusPill status={c.status} />
                  </span>
                ))}
              </Row>
            )}

            {m.predicted && (
              <div className="opt-card" style={{ background: "#1a1333", borderColor: "#3b1d6e" }}>
                <div className="opt-title">Best predicted settings <span className="muted h-sub">estimated before this model was downloaded</span>
                  <span className="prov prov-est">PREDICTED · NOT MEASURED</span>
                </div>
                <div className="opt-grid">
                  <div className="opt-stat"><span className="num">{bandText(m.predicted.speed?.decode) || "—"}</span><span className="lbl">decode tok/s (estimate)</span></div>
                  <div className="opt-stat"><span className="num">{fmtTokens(m.predicted.context_tokens)}</span><span className="lbl">context planned</span></div>
                  <div className="opt-stat"><span className="num">{verdictPill(m.predicted.verdict).text}</span><span className="lbl">expected fit</span></div>
                </div>
                <div className="muted small" style={{ marginTop: 6 }}>
                  {prof?.decode_tps && m.predicted.speed?.decode?.value
                    ? `Measured on this computer: ${fmtNum(prof.decode_tps, 1)} tok/s — ${compareText(m.predicted.speed.decode.value, prof.decode_tps)} the estimate. The measured settings are used.`
                    : "Auto Optimize starts from these settings, then measures. Its result replaces this estimate."}
                </div>
              </div>
            )}

            {m.last_run && !prof && (() => {
              const st = m.last_run.status;
              const when = (m.last_run.finished_at || "").slice(0, 10);
              const tps = m.last_run.decode_tps ? `${fmtNum(m.last_run.decode_tps, 1)} tok/s decode` : "";
              const text = st === "COMPLETED_WITH_WINNER" ? `Last optimization (${when}): verified ${tps}`
                : st === "COMPLETED_BASELINE_RETAINED" ? `Last optimization (${when}): measured; the current settings remained the best`
                : st === "CANCELLED" ? `Last optimization (${when}): canceled`
                : st === "INTERRUPTED" ? `Last optimization (${when}): interrupted by closing the app`
                : st === "FAILED" ? `Last optimization (${when}): failed`
                : `Last optimization (${when}): no verified winner; Auto Optimize keeps the details`;
              return <Banner kind={st === "COMPLETED_WITH_WINNER" || st === "COMPLETED_BASELINE_RETAINED" ? "info" : "warn"}>{text}.</Banner>;
            })()}

            {prof && prof.decode_tps ? (
              <div className="opt-card">
                <div className="opt-title">Best verified settings <span className="muted h-sub">measured on this computer</span>
                  <span className={`prov ${prof.validation_state === "validated" ? "prov-measured" : "prov-est"}`}>
                    {prof.validation_state === "validated" ? "MEASURED · VERIFIED" : "MEASURED · UNVERIFIED"}
                  </span>
                </div>
                <div className="opt-grid">
                  <div className="opt-stat"><span className="num">{fmtNum(prof.decode_tps, 1)}</span><span className="lbl">decode tok/s</span></div>
                  <div className="opt-stat"><span className="num">{fmtNum(prof.prefill_tps, 0)}</span><span className="lbl">prefill tok/s</span></div>
                  <div className="opt-stat"><span className="num">{fmtNum(prof.ttft_ms, 0)}</span><span className="lbl">first token ms</span></div>
                  <div className="opt-stat"><span className="num">{fmtTokens(prof.tested_ctx)}</span><span className="lbl">context tested</span></div>
                  <div className="opt-stat"><span className="num">{fmtNum(prof.peak_vram_mib, 0)}</span><span className="lbl">VRAM peak MiB</span></div>
                  <div className="opt-stat"><span className="num">{prof.backend_id}</span><span className="lbl">engine{prof.backend_build ? ` build ${buildLabel(prof.backend_build)}` : ""}</span></div>
                </div>
                <div className="muted small" style={{ marginTop: 6 }}>
                  Measured on this computer{prof.updated_at ? ` on ${prof.updated_at.slice(0, 10)}` : ""} — the fastest of the settings tried, not a theoretical maximum.
                  {m.profile_stale && " The model file, engine or hardware changed since these were measured; run Auto Optimize to check them again."}
                </div>
              </div>
            ) : bench ? (
              <Banner kind="info">
                Measured at {fmtNum(bench.decode_tps, 1)} tok/s decode in a single benchmark. <Btn onClick={() => onNavigate("optimize", m.id)}>Auto Optimize</Btn> searches for faster settings and saves the best.
              </Banner>
            ) : (
              <Banner kind="warn">Not optimized yet. <Btn onClick={() => onNavigate("optimize", m.id)}>Auto Optimize</Btn> finds the fastest settings for this computer by measuring them.</Banner>
            )}
            {!m.present && <Banner kind="error">The file is missing: <span className="mono small">{m.local_path}</span>. Connect the drive or folder, then re-check above.</Banner>}
          </div>
        );
      })}

      {foundAccessories.length > 0 && (
        <div className="card">
          <h2>Vision projectors <span className="muted h-sub">found in your folders — accessories, not models</span></h2>
          <p className="muted small" style={{ marginTop: 0 }}>
            These files give a model the ability to read images. NIS has not verified image input, so it does not load
            them; keep each one beside the model it came with. Nothing here needs your attention.
          </p>
          {foundAccessories.map((m: any) => (
            <Row key={m.id} k={m.present ? m.file_name : `${m.file_name} (file missing)`}>
              <span className="muted small">{m.size_bytes ? fmtBytes(m.size_bytes) : ""}</span>
              <Btn small onClick={() => api.reveal(m.local_path).catch((e) => setMsg({ kind: "error", text: errMsg(e) }))} disabled={!m.present}>Show in Folder</Btn>
            </Row>
          ))}
        </div>
      )}
    </div>
  );
}

/** How a measurement relates to the earlier prediction, in plain words. */
function compareText(estimated: number, measured: number): string {
  const pct = Math.round((100 * (measured - estimated)) / estimated);
  if (Math.abs(pct) <= 10) return `within ${Math.abs(pct) || 1}% of`;
  return `${Math.abs(pct)}% ${pct > 0 ? "faster than" : "slower than"}`;
}
