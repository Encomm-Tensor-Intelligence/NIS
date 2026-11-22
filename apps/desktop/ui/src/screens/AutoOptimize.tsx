import React, { useEffect, useRef, useState } from "react";
import { api, fmtNum } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";

export function AutoOptimize({ runtime, onNavigate }: any) {
  const [models, setModels] = useState<any[]>([]);
  const [artifactId, setArtifactId] = useState("");
  const [objective, setObjective] = useState("balanced");
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const pollRef = useRef<any>(null);
  // backend competition state (Phase C)
  const [backends, setBackends] = useState<any[]>([]);
  const [compBackends, setCompBackends] = useState<string[]>(["llama.cpp"]);
  const [compJob, setCompJob] = useState<string | null>(null);
  const [compStatus, setCompStatus] = useState<any>(null);
  // one-click staging: preparation happens BEFORE trials, with visible stages
  const [prepStage, setPrepStage] = useState<string | null>(null);
  const [prepInfo, setPrepInfo] = useState<any[]>([]);
  const [convertJob, setConvertJob] = useState<string | null>(null);
  const [convertStatus, setConvertStatus] = useState<any>(null);

  useEffect(() => {
    if (!convertJob) return;
    const poll = setInterval(async () => {
      try {
        const r = await fetch(`/api/models/convert/${convertJob}`).then((x) => x.json());
        setConvertStatus(r);
        if (r.status === "done" || r.status === "error") clearInterval(poll);
      } catch { /* */ }
    }, 3000);
    return () => clearInterval(poll);
  }, [convertJob]);

  const convertNow = async (artifactId: string) => {
    const r = await fetch(`/api/models/${artifactId}/convert/ninfer`, { method: "POST" }).then((x) => x.json());
    setConvertJob(r.convert_id);
    setPrepStage("Converting GGUF → ninfer (CPU; may take a long time)…");
  };

  // P3: resolve preparation for every selected backend before trials start.
  const prepareBackends = async (artifactId: string, list: string[]): Promise<string[]> => {
    const ready: string[] = [];
    const infos: any[] = [];
    for (const b of list) {
      setPrepStage(`Preparing ${b}…`);
      try {
        const r = await fetch(`/api/models/${artifactId}/prepare/${b}`).then((x) => x.json());
        infos.push({ backend: b, ...r });
        if (r.status === "READY") ready.push(b);
        else if (b === "ninfer" && r.status === "NEEDS_DOWNLOAD" && artifactId) {
          // published conversion available on HF — surface it; benchmark proceeds with llama.cpp
          infos[infos.length - 1].hint = `open Find Models → ${r.recommended_repo} to download the publisher conversion`;
        }
      } catch { /* keep going with the others */ }
    }
    setPrepInfo(infos);
    return ready;
  };

  useEffect(() => {
    api.localModels().then((ms) => {
      setModels(ms);
      if (ms.length && !artifactId) setArtifactId(ms[0].id);
    }).catch(() => {});
    api.backends().then((bs: any[]) => {
      const ready = bs.filter((b) => b.present && b.status === "READY").map((b) => b.backend_id);
      setBackends(bs);
      if (ready.length) setCompBackends(ready);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (!jobId) return;
    const poll = setInterval(async () => {
      try {
        const st = await api.optimizeStatus(jobId);
        setStatus(st);
        if (st.done) { clearInterval(poll); }
      } catch (e: any) { setErr(e.message); clearInterval(poll); }
    }, 1500);
    pollRef.current = poll;
    return () => clearInterval(poll);
  }, [jobId]);

  useEffect(() => {
    if (!compJob) return;
    const poll = setInterval(async () => {
      try {
        const st = await api.competitionStatus(compJob);
        setCompStatus(st);
        if (st.status === "done" || st.status === "error") clearInterval(poll);
      } catch { /* transient */ }
    }, 2000);
    return () => clearInterval(poll);
  }, [compJob]);

  const runCompetition = async () => {
    setErr(null); setCompStatus(null);
    try {
      const ready = await prepareBackends(artifactId, compBackends);
      if (!ready.length) {
        setErr("No selected backend is ready for this model — see preparation notes below.");
        return;
      }
      const r = await api.startCompetition({
        artifact_id: artifactId, backends: ready, contexts: [4096, 8192],
        repeats: 2,
        per_backend_config: {
          "llama.cpp": { gpu_layers: 999, cpu_moe: true, moe_cache_mib: 512, moe_cache_cpu_share: 0.5, flash_attn: "on", kv_k: "q8_0", kv_v: "q8_0" },
          "ninfer": { cpu_moe: true, moe_cache_mib: 1024, kv_k: "auto" },
        },
      });
      setCompJob(r.competition_id);
    } catch (e: any) { setErr(e.message); }
  };

  const start = async () => {
    setErr(null); setStatus(null);
    try {
      const r = await api.startOptimize({ artifact_id: artifactId, objective, context_tokens: 4096 });
      setJobId(r.optimize_id);
    } catch (e: any) { setErr(e.message); }
  };

  const result = status?.result;
  const trials = result?.results || [];
  const events = status?.events || result?.events || [];

  return (
    <div className="screen">
      <h1>Auto Optimize <span className="muted h-sub">bounded trials on this machine; winner must beat baseline or it is not applied</span></h1>
      {err && <Banner kind="error">{err}</Banner>}
      <div className="card">
        <Row k="Model">
          <select value={artifactId} onChange={(e) => setArtifactId(e.target.value)}>
            {models.map((m) => <option key={m.id} value={m.id}>{m.file_name}{m.is_moe ? " · MoE" : ""}</option>)}
          </select>
        </Row>
        <Row k="Objective">
          <select value={objective} onChange={(e) => setObjective(e.target.value)}>
            <option value="speed">Speed (decode-first)</option>
            <option value="balanced">Balanced</option>
            <option value="max_context">Max context friendliness</option>
          </select>
        </Row>
        <Row k="Note"><span className="muted">quantization quality is never changed by the tuner; trials run at 4K context, 1024→256 workload; the active model is stopped during trials</span></Row>
        <div style={{ marginTop: 10, display: "flex", gap: 8 }}>
          <Btn kind="primary" onClick={start} disabled={!artifactId || (jobId != null && !status?.done)}>
            {jobId && !status?.done ? "Trials running…" : "Start bounded optimization"}
          </Btn>
          {jobId && !status?.done && <Btn kind="danger" onClick={() => api.cancelOptimize(jobId)}>Cancel</Btn>}
        </div>
      </div>

      {status && (
        <div className="card">
          <h2>Trials {status.done ? "(complete)" : "(running)"}</h2>
          <table className="tbl">
            <thead><tr><th>#</th><th>Config</th><th>Decode</th><th>Prefill</th><th>Score</th><th>Status</th></tr></thead>
            <tbody>
              {trials.map((t: any, i: number) => (
                <tr key={i}>
                  <td>{i}</td>
                  <td className="mono">{JSON.stringify(t.config || t.config_json || "?").slice(0, 90)}</td>
                  <td>{t.decode_tps ? fmtNum(t.decode_tps, 1) : <span className="muted">{t.error ? "error" : "—"}</span>}</td>
                  <td>{t.prefill_tps ? fmtNum(t.prefill_tps, 0) : "—"}</td>
                  <td>{t.score != null ? fmtNum(t.score, 1) : "—"}</td>
                  <td>{t.verified === true ? <StatusPill status="READY" /> : t.error ? <StatusPill status="INCOMPATIBLE" /> : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {result?.ok && (() => {
        const w = result.winner || {};
        const verified = w.verified === true;
        return (
          <>
            <div className="card opt-card">
              <div className="opt-title">Optimized Performance
                <span className={`prov ${verified ? "prov-measured" : "prov-est"}`}>
                  {verified ? "MEASURED · VERIFIED" : "MEASURED · UNVERIFIED"}
                </span>
              </div>
              <div className="opt-grid">
                <div className="opt-stat"><span className="num">{w.decode_tps ? fmtNum(w.decode_tps, 1) : "—"}</span><span className="lbl">decode tok/s</span></div>
                <div className="opt-stat"><span className="num">{w.prefill_tps ? fmtNum(w.prefill_tps, 0) : "—"}</span><span className="lbl">prefill tok/s</span></div>
                <div className="opt-stat"><span className="num">{w.ttft_ms ? fmtNum(w.ttft_ms, 0) : "—"}</span><span className="lbl">TTFT ms</span></div>
                <div className="opt-stat"><span className="num">4K</span><span className="lbl">tested context</span></div>
                <div className="opt-stat"><span className="num">{result.results?.[0]?.peak_vram_mib ? fmtNum(result.results[0].peak_vram_mib, 0) : "—"}</span><span className="lbl">VRAM MiB (peak)</span></div>
                <div className="opt-stat"><span className="num">llama.cpp</span><span className="lbl">backend</span></div>
              </div>
              <div className="muted small" style={{ marginTop: 6 }}>
                Fastest verified configuration found within this search budget — not a theoretical maximum.
                Workload: 1024-token prompt → 256 generated tokens, representative interactive use.
              </div>
            </div>
            <div className="card">
              <h2>Conclusion</h2>
              <Banner kind={result.conclusion === "candidate-wins" ? "info" : "warn"}>
                <b>{result.conclusion}</b>
                {result.conclusion === "baseline-retained-no-significant-win"
                  ? " — no candidate beat the baseline beyond noise; baseline is truthfully retained."
                  : result.conclusion === "candidate-wins"
                  ? ` — winner: ${JSON.stringify(w.config)}`
                  : ""}
              </Banner>
              <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                {result.profile_id && (
                  <Btn kind="primary" onClick={() => api.applyProfile(result.profile_id).then(() => onNavigate("chat"))}>
                    Apply & Run with these settings
                  </Btn>
                )}
                <Btn onClick={() => onNavigate("mymodels")}>See My Models</Btn>
              </div>
            </div>
          </>
        );
      })()}

      {events.length > 0 && (
        <div className="card">
          <h2>Evidence log</h2>
          <pre className="logs">{events.map((e: any) => JSON.stringify(e)).join("\n")}</pre>
        </div>
      )}

      <div className="card">
        <h2>Backend competition <span className="muted h-sub">standardized uncached trials per backend; quality-gated verdicts</span></h2>
        <Row k="Model">
          <select value={artifactId} onChange={(e) => setArtifactId(e.target.value)}>
            {models.map((m) => <option key={m.id} value={m.id}>{m.file_name}{m.is_moe ? " · MoE" : ""}</option>)}
          </select>
        </Row>
        <Row k="Backends">
          {backends.filter((b) => b.present).map((b) => (
            <label key={b.backend_id} style={{ marginRight: 12 }}>
              <input type="checkbox" checked={compBackends.includes(b.backend_id)}
                     onChange={(e) => setCompBackends(e.target.checked
                       ? [...compBackends, b.backend_id]
                       : compBackends.filter((x) => x !== b.backend_id))} />
              {" "}{b.backend_id}{b.status !== "READY" ? ` (${b.status})` : ""}
            </label>
          ))}
        </Row>
        <Row k="Note"><span className="muted">contexts 4K→8K; 16K+ only after verified memory feasibility; quant comparisons carry the artifact label</span></Row>
        <div style={{ marginTop: 10 }}>
          <Btn kind="primary" onClick={runCompetition} disabled={!artifactId || !compBackends.length || (!!compJob && compStatus?.status === "running")}>
            {compJob && compStatus?.status === "running" ? "Competition running…" : "Run backend competition"}
          </Btn>
        </div>
        {compStatus?.result && (() => {
          const r = compStatus.result;
          const vd: any = r.verdicts || {};
          return (
            <>
              <table className="tbl" style={{ marginTop: 10 }}>
                <thead><tr><th>Backend</th><th>Verdict</th><th>Decode (median)</th><th>Prefill (median)</th><th>TTFT (median)</th><th>Contexts</th><th>Runs</th></tr></thead>
                <tbody>
                  {Object.entries(vd).map(([b, v]: any) => (
                    <tr key={b}>
                      <td>{b}</td>
                      <td><StatusPill status={v.status === "valid" ? "READY" : "INCOMPATIBLE"} /> {v.status !== "valid" ? <span className="muted small">{v.reason}</span> : null}</td>
                      <td>{v.decode_tps_median ? fmtNum(v.decode_tps_median, 1) : "—"}</td>
                      <td>{v.prefill_tps_median ? fmtNum(v.prefill_tps_median, 0) : "—"}</td>
                      <td>{v.ttft_ms_median ? fmtNum(v.ttft_ms_median, 0) : "—"} ms</td>
                      <td className="mono small">{(v.contexts_valid || []).join(", ") || "—"}</td>
                      <td>{v.repeats ?? 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <details style={{ marginTop: 8 }}>
                <summary className="muted">per-context rows ({r.rows?.length || 0})</summary>
                <table className="tbl">
                  <thead><tr><th>Backend</th><th>Ctx</th><th>Workload</th><th>Decode</th><th>Prefill</th><th>Cache n</th><th>Peak VRAM</th><th>Status</th></tr></thead>
                  <tbody>
                    {(r.rows || []).map((row: any, i: number) => (
                      <tr key={i}>
                        <td>{row.backend_id}</td>
                        <td>{row.ctx || "—"}</td>
                        <td className="mono small">{row.prompt_tokens ? `${row.prompt_tokens}→${row.output_tokens}` : "—"}</td>
                        <td>{row.decode_tps ? fmtNum(row.decode_tps, 1) : <span className="muted">{row.error ? "error" : "—"}</span>}</td>
                        <td>{row.prefill_tps ? fmtNum(row.prefill_tps, 0) : "—"}</td>
                        <td>{row.cache_n ?? "—"}</td>
                        <td>{row.peak_vram_mib ? fmtNum(row.peak_vram_mib, 0) : "—"} MiB</td>
                        <td>{row.quality_ok === false ? <StatusPill status="INCOMPATIBLE" /> : row.error ? <StatusPill status="UNKNOWN" /> : <StatusPill status="ok" />}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>
            </>
          );
        })()}
        {prepStage && <Banner kind="info">{prepStage}</Banner>}
        {prepInfo.map((p: any, i: number) => (
          <div key={i} className="row">
            <span className="mono small">{p.backend}</span>
            <StatusPill status={p.status === "READY" ? "READY" : p.status === "NEEDS_DOWNLOAD" ? "warn" : "UNKNOWN"} />
            <span className="muted small">{p.hint || p.reason || (p.status === "READY" ? "native artifact" : "")}</span>
            {p.status === "NEEDS_DOWNLOAD" && p.recommended_repo && (
              <Btn onClick={() => onNavigate({ details: p.recommended_repo })}>Get conversion from Find Models →</Btn>
            )}
          </div>
        ))}
        {convertStatus && (
          <Banner kind={convertStatus.status === "error" ? "error" : convertStatus.status === "done" ? "info" : "warn"}>
            conversion: {convertStatus.status} {convertStatus.last_stage ? `· stage ${convertStatus.last_stage}` : ""}
            {convertStatus.error ? ` — ${convertStatus.error}` : ""}
            {convertStatus.status === "done" ? ` — ${convertStatus.artifact}` : ""}
          </Banner>
        )}
        {compStatus?.status === "running" && <Banner kind="info">Standardized trials in progress — the runtime is being switched between backends; chat is unavailable until it finishes.</Banner>}
        {compStatus?.status === "error" && <Banner kind="error">{compStatus.error}</Banner>}
      </div>
    </div>
  );
}
