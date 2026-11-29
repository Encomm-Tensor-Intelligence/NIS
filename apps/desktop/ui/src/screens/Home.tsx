import React, { useState } from "react";
import { api, errMsg, fmtBytes, fmtNum, fmtTokens, runnable, telemetryProv, usePoll } from "../api";
import { Banner, Btn, Gauge, Row, Stat, StatusPill } from "../components";

type Note = { kind: "info" | "warn" | "error"; text: string };

function fmtDate(iso: string | null | undefined): string {
  return iso ? iso.slice(0, 10) : "—";
}

export function Home({ onNavigate, tel, runtime }: any) {
  const [hw, setHw] = useState<any>(null);
  const [scanning, setScanning] = useState(false);
  const [note, setNote] = useState<Note | null>(null);
  const health = usePoll<any>(() => api.health(), 10000);
  const models = runnable(usePoll<any[]>(() => api.localModels(), 8000));
  const backends = usePoll<any[]>(() => api.backends(), 15000) || [];
  const firstRun = usePoll<any>(() => api.firstlaunch().catch(() => false), 60000);

  const loadHardware = async () => {
    try { setHw(await api.hardware()); } catch { /* offline */ }
  };
  React.useEffect(() => { loadHardware(); }, []);

  const doScan = async () => {
    setScanning(true); setNote(null);
    try { setHw(await api.scanHardware()); } catch (e) { setNote({ kind: "error", text: errMsg(e) }); } finally { setScanning(false); }
  };

  const gpu = hw?.gpus?.[0];
  const s = tel?.signals || {};
  const sig = (k: string) => { const x = s[k] || { value: null, status: "unavailable", series: [] }; return { ...x, prov: telemetryProv(x) }; }
  const loaded = runtime?.state === "ready";
  const mp = runtime?.measured_placement;
  const pp = runtime?.predicted_placement;
  const gap = runtime?.planner_gap;
  const inference = runtime?.inference || {};
  const lastReq = inference.last_request;
  const liveReq = (inference.live || [])[0];
  const engineReq = runtime?.backend_last_request;
  const ctxCapacity = runtime?.applied_config?.context_tokens;
  const optimized = models.filter((m: any) => m.profile?.decode_tps);

  return (
    <div className="screen">
      <h1>Dashboard <span className="muted h-sub">your computer, your models, and what has really been measured</span></h1>
      {note && <Banner kind={note.kind}>{note.text}</Banner>}

      {firstRun && firstRun !== false && !firstRun.has_models && (
        <div className="card opt-card">
          <div className="opt-title">Welcome — get your first model running</div>
          <ol style={{ margin: "0 0 8px 18px", fontSize: 13 }}>
            <li>Already have models in a folder? Add it in <Btn onClick={() => onNavigate("mymodels")}>My Models</Btn> — files stay where they are.</li>
            <li>Or <Btn onClick={() => onNavigate("discover")}>Find Models</Btn> on Hugging Face and download one.</li>
            <li>Select the model and click <b>Auto Optimize</b>. NIS measures settings and keeps the fastest that answers correctly.</li>
            <li><Btn onClick={() => onNavigate("chat")}>Run / Chat</Btn> — locally, no account.</li>
          </ol>
          {firstRun.gpu && <div className="muted small">Graphics card detected: {firstRun.gpu}. Suggested download folder: {firstRun.suggested_download_dir}</div>}
          {(firstRun.model_folder_candidates || []).filter((c: any) => c.likely_models).length > 0 && (
            <div className="muted small">Found model folders: {(firstRun.model_folder_candidates || []).filter((c: any) => c.likely_models).map((c: any) => c.path).join(", ")}</div>
          )}
        </div>
      )}

      {health && !health.hardware_scanned && !hw?.scanned && (
        <Banner kind="info">Hardware has not been identified yet. A scan reads your processor, graphics card and memory so NIS can tell what will fit. <Btn onClick={doScan} disabled={scanning}>{scanning ? "Scanning…" : "Identify hardware"}</Btn></Banner>
      )}

      <div className="gauges">
        <Gauge label="GPU load" value={sig("gpu_util").value} unit="%" prov={sig("gpu_util").prov}
               pct={(sig("gpu_util").value || 0) / 100} series={sig("gpu_util").series} />
        <Gauge label="GPU memory in use" value={sig("gpu_vram_used_mib").value} unit="MiB" prov={sig("gpu_vram_used_mib").prov}
               max={sig("gpu_vram_total_mib").value} series={sig("gpu_vram_used_mib").series} color="#f78166"
               />
        <Gauge label="GPU temperature" value={sig("gpu_temp_c").value} unit="°C" prov={sig("gpu_temp_c").prov} max={100}
               series={sig("gpu_temp_c").series} color="#d29922" />
        <Gauge label="GPU power" value={sig("gpu_power_w").value} unit="W" prov={sig("gpu_power_w").prov} max={gpu?.power_limit_w ?? null}
               series={sig("gpu_power_w").series} color="#8957e5" />
      </div>

      <div className="card">
        <h2>Right now {loaded && runtime?.artifact_id ? <span className="muted h-sub">{models.find((m: any) => m.id === runtime.artifact_id)?.file_name || "model"} on {runtime.backend_id}</span> : null}</h2>
        {loaded ? (
          <>
            <div className="stat-row">
              <Stat value={liveReq?.decode_tps != null ? fmtNum(liveReq.decode_tps, 1) : lastReq?.decode_tps != null ? fmtNum(lastReq.decode_tps, 1) : "—"}
                    label="generation tok/s" prov={liveReq?.decode_tps != null || lastReq?.decode_tps != null ? "MEASURED (timed by NIS)" : undefined}
                    hint={liveReq?.decode_tps != null ? "answering now" : lastReq ? "last reply" : "no reply yet"} />
              <Stat value={liveReq?.ttft_ms != null ? fmtNum(liveReq.ttft_ms, 0) : lastReq?.ttft_ms != null ? fmtNum(lastReq.ttft_ms, 0) : "—"}
                    label="first token ms" prov={liveReq?.ttft_ms != null || lastReq?.ttft_ms != null ? "MEASURED (timed by NIS)" : undefined} />
              <Stat value={engineReq?.decode_tps != null ? fmtNum(engineReq.decode_tps, 1) : "—"} label="engine-reported tok/s" prov={engineReq?.decode_tps != null ? "MEASURED (engine log)" : undefined}
                    hint={engineReq?.draft ? `draft accepted ${fmtNum(engineReq.draft.acceptance_pct, 0)}%` : undefined} />
              <Stat value={engineReq?.prefill_tps != null ? fmtNum(engineReq.prefill_tps, 0) : "—"} label="prompt read tok/s" prov={engineReq?.prefill_tps != null ? "MEASURED (engine log)" : undefined} />
            </div>
            <Row k="Memory in use">
              {mp?.device_total_mib != null ? `${fmtNum(mp.device_total_mib, 0)} MiB of GPU memory for this model` : ""}
              {mp?.host_total_mib ? ` · ${fmtNum(mp.host_total_mib, 0)} MiB of system RAM` : ""}
              {!mp && " the engine has not reported its allocation"}
            </Row>
            <Row k="Actions">
              <Btn kind="primary" onClick={() => onNavigate("chat")}>Chat</Btn>
              <Btn onClick={() => onNavigate("telemetry")}>Live telemetry</Btn>
            </Row>
          </>
        ) : (
          <p className="muted" style={{ margin: 0 }}>
            No model is loaded, so there is nothing to measure. Speed numbers appear only while a model is really answering.
          </p>
        )}
      </div>

      <div className="cols">
        <div className="card">
          <h2>This computer {hw?.scanned_at ? <span className="muted h-sub">identified {fmtDate(hw.scanned_at)}</span> : null}</h2>
          {hw?.scanned ? (
            <>
              <Row k="Processor">{hw.cpu_model || "—"} · {hw.cpu_physical_cores ?? "?"} cores / {hw.cpu_logical_cores ?? "?"} threads</Row>
              <Row k="Graphics">{gpu ? `${gpu.name} · ${fmtNum(gpu.vram_total_mib, 0)} MiB memory` : "no NVIDIA graphics card detected — models will run on the processor"}</Row>
              <Row k="GPU memory free">{gpu ? `${fmtNum(sig("gpu_vram_free_mib").value ?? gpu.vram_free_mib, 0)} of ${fmtNum(gpu.vram_total_mib, 0)} MiB` : "—"}</Row>
              <Row k="System RAM">{hw.ram_total_mib ? `${fmtNum(sig("ram_available_mib").value ?? hw.ram_available_mib, 0)} of ${fmtNum(hw.ram_total_mib, 0)} MiB available` : "—"}</Row>
              {gpu?.driver_version && <Row k="Driver">{gpu.driver_version}{gpu.cuda_driver_version ? ` · supports CUDA ${gpu.cuda_driver_version}` : ""}</Row>}
              <div style={{ marginTop: 8 }}><Btn onClick={doScan} disabled={scanning}>{scanning ? "Scanning…" : "Scan again"}</Btn></div>
            </>
          ) : (
            <div>
              <p>Not identified yet.</p>
              <Btn kind="primary" onClick={doScan} disabled={scanning}>{scanning ? "Scanning…" : "Identify hardware"}</Btn>
            </div>
          )}
        </div>
        <div className="card">
          <h2>Inference engines <span className="muted h-sub">the software that runs models</span></h2>
          {backends.length === 0 && <p className="muted">Could not read engine status.</p>}
          {backends.map((b: any) => (
            <Row key={b.backend_id} k={b.backend_id}>
              <StatusPill status={b.status} title={b.reason} />
              <span className="muted small">{b.version ? `version ${b.version}` : (b.managed === false ? "not run by NIS" : "")}</span>
              {b.status === "MISSING" && b.install?.recommended && <Btn onClick={() => onNavigate("diag")}>Install</Btn>}
            </Row>
          ))}
          <Btn onClick={() => onNavigate("diag")}>Engines &amp; diagnostics</Btn>
        </div>
      </div>

      <div className="card">
        <h2>Verified performance <span className="muted h-sub">measured on this computer by Auto Optimize or a benchmark</span></h2>
        {optimized.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No model has been optimized yet. Run <Btn onClick={() => onNavigate("optimize")}>Auto Optimize</Btn> on a model; its measured speed will show here.
          </p>
        ) : (
          <table className="tbl">
            <thead><tr><th>Model</th><th>Engine</th><th>Decode</th><th>Prefill</th><th>First token</th><th>Context tested</th><th>Measured</th><th></th></tr></thead>
            <tbody>
              {optimized.map((m: any) => {
                const p = m.profile;
                const running = runtime?.artifact_id === m.id && loaded;
                return (
                  <tr key={m.id} className={running ? "tr-active" : ""}>
                    <td>{m.file_name}{m.profile_stale ? <span className="pill warn" style={{ marginLeft: 8 }} title="The model, engine or hardware changed since measuring">RE-CHECK</span> : null}</td>
                    <td>{p.backend_id}</td>
                    <td>{fmtNum(p.decode_tps, 1)} tok/s</td>
                    <td>{fmtNum(p.prefill_tps, 0)} tok/s</td>
                    <td>{fmtNum(p.ttft_ms, 0)} ms</td>
                    <td>{fmtTokens(p.tested_ctx)}</td>
                    <td className="muted">{fmtDate(p.updated_at)}</td>
                    <td>{running ? <Btn onClick={() => onNavigate("chat")}>Chat</Btn> : <Btn onClick={() => onNavigate("mymodels", m.id)}>My Models</Btn>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {loaded && (
        <div className="card">
          <h2>Memory: predicted vs actual <span className="muted h-sub">what NIS estimated for these settings, next to what the engine reports it allocated</span></h2>
          {mp?.complete ? (
            <table className="tbl">
              <thead><tr><th>Part</th><th>Predicted</th><th>Actual (engine)</th><th>Difference</th></tr></thead>
              <tbody>
                {mp.backend === "llama.cpp" ? (
                  <>
                    <tr>
                      <td>Model weights on the GPU</td>
                      <td>{fmtNum((pp?.components?.weights_non_expert_vram_mib ?? 0) + (pp?.components?.weights_expert_vram_mib ?? 0), 0)} MiB</td>
                      <td>{fmtNum(mp.weights_device_mib, 0)} MiB</td>
                      <td className="small">{gap?.device_weights?.accuracy || "not compared"}</td>
                    </tr>
                    <tr>
                      <td>Model weights in system RAM</td>
                      <td>{fmtNum((pp?.components?.weights_expert_ram_mib ?? 0) + (pp?.components?.weights_cpu_layers_ram_mib ?? 0), 0)} MiB</td>
                      <td>{fmtNum(mp.weights_host_mib, 0)} MiB</td>
                      <td className="small">
                        {gap?.host_weights?.accuracy || "not compared"}
                        {gap?.host_weights?.accuracy === "planner over-estimated" && <span className="muted"> · memory-mapped weights are counted by the engine only once they have been read</span>}
                      </td>
                    </tr>
                    <tr>
                      <td>Context cache</td>
                      <td>{fmtNum(pp?.components?.kv_vram_mib_at_capacity, 0)} MiB</td>
                      <td>{fmtNum(mp.kv_device_mib, 0)} MiB</td>
                      <td className="small">{gap?.kv_cache?.accuracy || "not compared"}</td>
                    </tr>
                    <tr>
                      <td>Working memory</td>
                      <td>{fmtNum(pp?.components?.compute_buffers_mib_heuristic, 0)} MiB (rough estimate)</td>
                      <td>{fmtNum(mp.compute_device_mib, 0)} MiB</td>
                      <td className="small">{gap?.compute_buffers?.accuracy || "not compared"}</td>
                    </tr>
                    <tr className="tr-active">
                      <td>GPU memory for the model</td>
                      <td>{fmtNum((pp?.components?.vram_total_mib), 0)} MiB</td>
                      <td>{fmtNum(mp.device_total_mib, 0)} MiB</td>
                      <td className="small">{mp.offloaded_layers != null ? `${mp.offloaded_layers} of ${mp.layer_total} layers on the GPU` : ""}</td>
                    </tr>
                  </>
                ) : (
                  <>
                    <tr><td>Weights on the GPU</td><td>{fmtNum(pp?.components?.weights_device_vram_mib, 0)} MiB</td><td>{fmtNum((mp.device_weights_gib ?? 0) * 1024, 0)} MiB</td><td className="small muted">from the engine's startup report</td></tr>
                    <tr><td>Working memory</td><td>{fmtNum(pp?.components?.workspace_vram_mib, 0)} MiB</td><td>{fmtNum(mp.workspace_mib, 0)} MiB</td><td className="small muted"></td></tr>
                    <tr><td>Experts held in RAM</td><td>{fmtNum(pp?.components?.experts_host_ram_mib, 0)} MiB</td><td>{fmtNum(mp.expert?.pinned_expert_sources_mib, 0)} MiB</td><td className="small muted"></td></tr>
                    <tr><td>GPU expert cache</td><td>{fmtNum(pp?.components?.expert_cache_vram_mib, 0)} MiB</td><td>{fmtNum(mp.expert?.cache_mib, 0)} MiB</td><td className="small muted">{mp.expert?.cache_slots != null ? `${mp.expert.cache_slots} slots` : ""}</td></tr>
                    <tr><td>Context cache</td><td>{fmtNum(pp?.components?.kv_vram_mib_at_capacity, 0)} MiB</td><td>{fmtNum(mp.kv_max_mib, 0)} MiB</td><td className="small muted">{mp.kv ? `up to ${fmtTokens(mp.kv.tokens)} tokens, ${mp.kv.dtype}` : ""}</td></tr>
                  </>
                )}
              </tbody>
            </table>
          ) : (
            <p className="muted" style={{ margin: 0 }}>
              Estimated for these settings: about {fmtNum(pp?.components?.vram_total_mib, 0)} MiB of GPU memory and {fmtNum(pp?.components?.ram_total_mib, 0)} MiB of system RAM.
              The engine has not reported its actual allocation yet.
            </p>
          )}
          {mp?.cache_notes?.length > 0 && <div className="muted small">{mp.cache_notes.slice(-2).join(" · ")}</div>}
        </div>
      )}

      <div className="card">
        <h2>Models on this computer</h2>
        {models.length === 0 ? <p className="muted">No models yet. <Btn onClick={() => onNavigate("discover")}>Find Models</Btn></p> : (
          <table className="tbl">
            <thead><tr><th>Model</th><th>Type</th><th>Size</th><th>Status</th></tr></thead>
            <tbody>
              {models.map((m: any) => (
                <tr key={m.id} className={m.id === runtime?.artifact_id ? "tr-active" : ""}>
                  <td>{m.file_name}</td>
                  <td>{m.inspection?.arch || "?"}{m.is_moe ? " · MoE" : ""}</td>
                  <td>{m.size_bytes ? fmtBytes(m.size_bytes) : "—"}</td>
                  <td>{!m.present ? <StatusPill status="MISSING" /> : m.id === runtime?.artifact_id && loaded ? <StatusPill status="READY" /> : m.profile ? <span className="pill ok">OPTIMIZED</span> : <span className="pill muted">not optimized</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <div style={{ marginTop: 10 }} className="toolbar">
          <Btn onClick={() => onNavigate("discover")}>Find Models</Btn>
          <Btn onClick={() => onNavigate("mymodels")}>My Models</Btn>
        </div>
      </div>
    </div>
  );
}
