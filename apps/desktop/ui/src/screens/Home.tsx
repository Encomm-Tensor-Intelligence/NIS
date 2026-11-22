import React, { useEffect, useState } from "react";
import { api, fmtNum } from "../api";
import { Banner, Btn, Gauge, Row, StatusPill } from "../components";

export function Home({ onNavigate, tel, runtime }: any) {
  const [hw, setHw] = useState<any>(null);
  const [models, setModels] = useState<any[]>([]);
  const [health, setHealth] = useState<any>(null);
  const [best, setBest] = useState<any>(null);
  const [scanning, setScanning] = useState(false);
  const [firstRun, setFirstRun] = useState<any>(null);

  const refresh = async () => {
    try {
      setHw(await api.hardware());
      setModels(await api.localModels());
      setHealth(await api.health());
      if (firstRun === null) setFirstRun(await api.firstlaunch().catch(() => false));
    } catch (e: any) { /* offline */ }
  };
  useEffect(() => { refresh(); const t = setInterval(refresh, 10000); return () => clearInterval(t); }, []);

  const gpu = hw?.gpus?.[0];
  const state = runtime?.state || "idle";
  const active = models.find((m) => m.id === runtime?.artifact_id);
  const doScan = async () => {
    setScanning(true);
    try { setHw(await api.scanHardware()); } finally { setScanning(false); }
  };

  return (
    <div className="screen">
      <h1>Dashboard</h1>
      {firstRun && firstRun !== false && !firstRun.has_models && (
        <div className="card opt-card">
          <div className="opt-title">Welcome — let's get your first model running</div>
          <ol style={{ margin: "0 0 8px 18px", fontSize: 13 }}>
            <li>Pick where downloads are saved, and add folders with models you already have → <Btn onClick={() => onNavigate("mymodels")}>My Models</Btn></li>
            <li>Search Hugging Face → <Btn onClick={() => onNavigate("discover")}>Find Models</Btn></li>
            <li>Select a model and click <b>Auto Optimize</b> — NIS benchmarks and picks the fastest verified settings</li>
            <li><b>Run / Chat</b> — use it immediately, locally, no account</li>
          </ol>
          {firstRun.gpu && <div className="muted small">Detected GPU: {firstRun.gpu} · suggested download folder: {firstRun.suggested_download_dir}</div>}
          {firstRun.model_folder_candidates?.filter((c: any) => c.likely_models).length > 0 && (
            <div className="muted small">Found existing model folders: {firstRun.model_folder_candidates.filter((c: any) => c.likely_models).map((c: any) => c.path).join(", ")}</div>
          )}
        </div>
      )}
      {health && !health.hardware_scanned && (
        <Banner kind="warn">Hardware not scanned yet — run a scan for real measurements and memory planning.</Banner>
      )}
      <div className="gauges">
        <Gauge label="GPU util" value={tel?.signals?.gpu_util?.value} unit="%" prov={tel?.signals?.gpu_util?.status}
               pct={(tel?.signals?.gpu_util?.value || 0) / 100} series={tel?.signals?.gpu_util?.series} color="#58a6ff" />
        <Gauge label="VRAM used" value={tel?.signals?.gpu_vram_used_mib?.value} unit="MiB"
               prov={tel?.signals?.gpu_vram_used_mib?.status}
               pct={tel?.signals?.gpu_vram_used_mib?.value && tel?.signals?.gpu_vram_total_mib?.value
                    ? tel.signals.gpu_vram_used_mib.value / tel.signals.gpu_vram_total_mib.value : null}
               series={tel?.signals?.gpu_vram_used_mib?.series} color="#f78166" />
        <Gauge label="GPU temp" value={tel?.signals?.gpu_temp_c?.value} unit="°C" prov={tel?.signals?.gpu_temp_c?.status}
               pct={(tel?.signals?.gpu_temp_c?.value || 0) / 100}
               series={tel?.signals?.gpu_temp_c?.series} color="#d29922" />
        <Gauge label="GPU power" value={tel?.signals?.gpu_power_w?.value} unit="W" prov={tel?.signals?.gpu_power_w?.status}
               pct={(tel?.signals?.gpu_power_w?.value || 0) / 220}
               series={tel?.signals?.gpu_power_w?.series} color="#8957e5" />
      </div>

      <div className="cols">
        <div className="card">
          <h2>Machine</h2>
          {hw?.scanned ? (
            <>
              <Row k="OS">{hw.os_name} build {hw.os_build} {hw.wddm ? "· WDDM" : ""}</Row>
              <Row k="CPU">{hw.cpu_model} · {hw.cpu_physical_cores}C/{hw.cpu_logical_cores}T</Row>
              <Row k="GPU">{gpu ? `${gpu.name} · ${gpu.architecture} · PCIe ${gpu.pcie_gen}x${gpu.pcie_link_width}` : "none detected"}</Row>
              <Row k="VRAM">{gpu ? `${fmtNum(gpu.vram_free_mib, 0)} / ${fmtNum(gpu.vram_total_mib, 0)} MiB free` : "—"}</Row>
              <Row k="RAM">{fmtNum(hw.ram_available_mib, 0)} / {fmtNum(hw.ram_total_mib, 0)} MiB avail</Row>
              <Row k="Driver">{gpu?.driver_version || "—"} · CUDA {hw.cuda_driver_version || "—"}</Row>
              <Row k="Scanned at">{hw.scanned_at || "—"}</Row>
              <div style={{ marginTop: 8 }}><Btn onClick={doScan} disabled={scanning}>{scanning ? "Scanning…" : "Re-scan hardware"}</Btn></div>
            </>
          ) : (
            <div>
              <p>Not scanned in this session.</p>
              <Btn kind="primary" onClick={doScan} disabled={scanning}>Scan hardware</Btn>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Installed models</h2>
          {models.length === 0 ? <p>No local models. Discover and download some.</p> : (
            <table className="tbl">
              <thead><tr><th>Model</th><th>Arch</th><th>Size</th><th>State</th></tr></thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id} className={m.id === runtime?.artifact_id ? "tr-active" : ""}>
                    <td>{m.file_name}</td>
                    <td>{m.arch || "?"}{m.is_moe ? " · MoE" : ""}</td>
                    <td>{m.size_bytes ? `${(m.size_bytes / 1073741824).toFixed(2)} GiB` : "—"}</td>
                    <td>{m.id === runtime?.artifact_id ? <StatusPill status="READY" /> : <StatusPill status="idle" />}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div style={{ marginTop: 10, display: "flex", gap: 8 }}>
            <Btn onClick={() => onNavigate("discover")}>Discover models</Btn>
            <Btn onClick={() => onNavigate("config")} disabled={state !== "ready"}>Configuration Lab</Btn>
            <Btn onClick={() => onNavigate("chat")} disabled={state !== "ready"}>Chat</Btn>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Last measured performance (this machine, real runs)</h2>
        {active?.inspection ? (
          <p className="muted">Active: {active.file_name} · {active.arch} · ctx_train {fmtNum(active.inspection.context_train, 0)}</p>
        ) : <p className="muted">No model loaded. Measured numbers appear after a benchmark run — never before.</p>}
      </div>
    </div>
  );
}
