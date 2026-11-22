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

  useEffect(() => {
    api.localModels().then((ms) => {
      setModels(ms);
      if (ms.length && !artifactId) setArtifactId(ms[0].id);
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

      {result?.ok && (
        <div className="card">
          <h2>Conclusion</h2>
          <Banner kind={result.conclusion === "candidate-wins" ? "info" : "warn"}>
            <b>{result.conclusion}</b>
            {result.conclusion === "baseline-retained-no-significant-win"
              ? " — no candidate beat the baseline beyond noise; baseline is truthfully retained."
              : result.conclusion === "candidate-wins"
              ? ` — winner: ${JSON.stringify(result.winner?.config)}`
              : ""}
          </Banner>
          {result.profile_id && (
            <div style={{ marginTop: 8 }}>
              <Btn kind="primary" onClick={() => api.applyProfile(result.profile_id).then(() => onNavigate("config"))}>
                Apply winning profile {result.profile_id}
              </Btn>
            </div>
          )}
        </div>
      )}

      {events.length > 0 && (
        <div className="card">
          <h2>Evidence log</h2>
          <pre className="logs">{events.map((e: any) => JSON.stringify(e)).join("\n")}</pre>
        </div>
      )}
    </div>
  );
}
