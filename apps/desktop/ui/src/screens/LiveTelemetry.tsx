import React from "react";
import { api, fmtNum, provLabel, telemetryProv, usePoll } from "../api";
import { Banner, Gauge, Prov, Row, StatusPill } from "../components";

export function LiveTelemetry({ tel, runtime }: any) {
  const ready = runtime?.state === "ready";
  const status = usePoll<any>(() => api.runtimeStatus(), 2000, ready);
  const metrics = status?.backend_metrics || runtime?.backend_metrics;
  const logs: string[] = status?.logs_tail || runtime?.logs_tail || [];
  const engine = status?.backend_last_request || runtime?.backend_last_request;
  const live = status?.backend_live;
  const mp = status?.measured_placement || runtime?.measured_placement;
  const perCore: number[] | null = tel?.cpu_per_core_util?.value ?? null;

  const s = tel?.signals || {};
  const sig = (k: string) => { const x = s[k] || { value: null, status: "unavailable", series: [] }; return { ...x, prov: telemetryProv(x) }; }
  const first = (name: string) => (metrics?.[name] || [])[0]?.value;
  const hardware = usePoll<any>(() => api.hardware(), 60000);
  const powerLimit = hardware?.gpus?.[0]?.power_limit_w ?? null;

  const rows: [string, string][] = [
    ["Context cache in use", first("kv_cache_used_cells") != null ? fmtNum(first("kv_cache_used_cells"), 0) : "unavailable"],
    ["Prompt cache hits / misses", `${first("kv_cache_hits_total") != null ? fmtNum(first("kv_cache_hits_total"), 0) : "unavailable"} / ${first("kv_cache_misses_total") != null ? fmtNum(first("kv_cache_misses_total"), 0) : "unavailable"}`],
    ["Tokens read (total)", first("prompt_tokens_processed_total") != null ? fmtNum(first("prompt_tokens_processed_total"), 0) : "unavailable"],
    ["Tokens generated (total)", first("tokens_predicted_total") != null ? fmtNum(first("tokens_predicted_total"), 0) : "unavailable"],
  ];

  return (
    <div className="screen">
      <h1>Live Telemetry <span className="muted h-sub">every number says where it comes from; unavailable sensors are shown as unavailable</span></h1>
      <Row k="Model"><StatusPill status={runtime?.state} /> {runtime?.port ? `port ${runtime.port}` : ""} {runtime?.detail ? <span className="muted small">{runtime.detail}</span> : null}</Row>
      <div className="gauges">
        <Gauge label="GPU load" value={sig("gpu_util").value} unit="%" prov={sig("gpu_util").prov}
               pct={(sig("gpu_util").value || 0) / 100} series={sig("gpu_util").series} />
        <Gauge label="GPU memory in use (whole card)" value={sig("gpu_vram_used_mib").value} unit="MiB" prov={sig("gpu_vram_used_mib").prov}
               max={sig("gpu_vram_total_mib").value} series={sig("gpu_vram_used_mib").series} color="#f78166" />
        <Gauge label="CPU load" value={sig("cpu_util").value} unit="%" prov={sig("cpu_util").prov}
               max={100} series={sig("cpu_util").series} color="#3fb950" />
        <Gauge label="System RAM available" value={sig("ram_available_mib").value} unit="MiB" prov={sig("ram_available_mib").prov}
               series={sig("ram_available_mib").series} color="#3fb950" />
        <Gauge label="GPU temperature" value={sig("gpu_temp_c").value} unit="°C" prov={sig("gpu_temp_c").prov} max={100}
               series={sig("gpu_temp_c").series} color="#d29922" />
        <Gauge label="GPU power" value={sig("gpu_power_w").value} unit="W" prov={sig("gpu_power_w").prov} max={powerLimit}
               series={sig("gpu_power_w").series} color="#8957e5" />
        <Gauge label="GPU clock" value={sig("gpu_clock_mhz").value} unit="MHz" prov={sig("gpu_clock_mhz").prov}
               series={sig("gpu_clock_mhz").series} color="#8957e5" />
        <Gauge label="Disk read" value={sig("disk_read_mib_s").value} unit="MiB/s" prov={sig("disk_read_mib_s").prov}
               series={sig("disk_read_mib_s").series} color="#a371f7" />
      </div>

      <div className="cols">
        <div className="card">
          <h2>What the model is using <span className="muted h-sub">measured while it runs</span></h2>
          {ready ? (
            <>
              <Row k="Model process memory"><Gauge label="" value={sig("backend_ram_mib").value} unit="MiB" prov={sig("backend_ram_mib").prov} series={sig("backend_ram_mib").series} color="#f78166" /></Row>
              <Row k="Model process committed"><span>{sig("backend_commit_mib").value != null ? `${fmtNum(sig("backend_commit_mib").value, 0)} MiB` : "—"}</span>
                <Prov p={sig("backend_commit_mib").prov} /> <span className="muted small">memory Windows has promised the process, including pinned experts</span></Row>
              {mp?.backend === "llama.cpp" && mp.complete && (
                <Row k="Allocated at load">
                  <span className="small">{fmtNum(mp.weights_device_mib, 0)} MiB weights on GPU · {fmtNum(mp.weights_host_mib, 0)} MiB in RAM · {fmtNum(mp.kv_device_mib, 0)} MiB context cache · {fmtNum(mp.compute_device_mib, 0)} MiB working memory</span>
                </Row>
              )}
              {mp?.backend === "ninfer" && mp.complete && mp.expert && (
                <Row k="Allocated at load">
                  <span className="small">{fmtNum((mp.device_weights_gib || 0) * 1024, 0)} MiB weights on GPU · {fmtNum(mp.expert.pinned_expert_sources_mib, 0)} MiB experts held in RAM · {fmtNum(mp.expert.layer_bank_mib, 0)} MiB layer banks · {fmtNum(mp.workspace_mib, 0)} MiB working memory</span>
                </Row>
              )}
              {mp?.cache_notes?.length > 0 && <Row k="Expert cache"><span className="small">{mp.cache_notes.slice(-3).join(" · ")}</span></Row>}
              {mp?.expert?.cache_slots != null && <Row k="Expert cache"><span className="small">{fmtNum(mp.expert.cache_mib, 0)} MiB · {mp.expert.cache_slots} slots</span></Row>}
              <Row k="Expert cache hit rate">
                <Prov p={null} /> <span className="muted small">this engine does not report expert cache hits</span>
              </Row>
            </>
          ) : <p className="muted">Load a model to see what it uses.</p>}
        </div>
        <div className="card">
          <h2>Latest request <span className="muted h-sub">the engine's own timing, read from its log</span></h2>
          {live && (live.decode_tps != null || live.prefill_tps != null) && (
            <Row k="Right now"><span className="small">{live.decode_tps != null ? `${fmtNum(live.decode_tps, 1)} tok/s generation` : ""}{live.prefill_tps != null ? ` · ${fmtNum(live.prefill_tps, 0)} tok/s reading prompt` : ""}{live.running ? ` · ${live.running} active` : ""}{live.host_share_pct != null ? ` · CPU ${fmtNum(live.host_share_pct, 1)}%` : ""}</span> <Prov p={live.provenance} /></Row>
          )}
          {engine ? (
            <>
              <Row k="Prompt read">{engine.prompt_per_second != null ? `${fmtNum(engine.prompt_per_second, 0)} tok/s (${fmtNum(engine.prompt_tokens ?? engine.prompt_n, 0)} tokens, {fmtNum(engine.prompt_ms, 0)} ms)` : "unavailable"}</Row>
              <Row k="Generation">{engine.decode_tps != null ? `${fmtNum(engine.decode_tps, 1)} tok/s (${fmtNum(engine.predicted_n, 0)} tokens)` : "unavailable"}</Row>
              <Row k="First token">{engine.ttft_ms != null ? `${fmtNum(engine.ttft_ms, 0)} ms` : "unavailable"}</Row>
              {engine.cache_n != null && <Row k="Prompt cache reuse">{fmtNum(engine.cache_n, 0)} tokens</Row>}
              {engine.draft && (
                <Row k="Draft acceptance"><span>{engine.draft.accepted} of {engine.draft.proposed} drafts accepted ({fmtNum(engine.draft.acceptance_pct, 0)}%)</span>
                  <span className="muted small">the engine drafts likely next tokens and keeps the ones the model confirms; a higher rate means faster generation</span></Row>
              )}
              <Row k="Source"><Prov p={engine.provenance} /></Row>
            </>
          ) : <p className="muted">No request has finished yet.</p>}
        </div>
      </div>

      <div className="cols">
        <div className="card">
          <h2>Engine counters <span className="muted h-sub">only what the engine exports</span></h2>
          {ready && metrics ? rows.map(([k, v]) => <Row key={k} k={k}>{v}</Row>) : <p className="muted">Load a model to see its counters.</p>}        </div>
        <div className="card">
          <h2>CPU cores <span className="muted h-sub">load per core, in order</span></h2>
          {perCore && perCore.length ? (
            <div className="cores" aria-label="Load per CPU core">
              {perCore.map((v, i) => <div key={i} className="core" title={`Core ${i + 1}: ${v.toFixed(0)}%`}><div className="core-fill" style={{ height: `${Math.min(100, v)}%` }} /><span>{i + 1}</span></div>)}
            </div>
          ) : <p className="muted">Per-core load is unavailable.</p>}
          {ready && (mp?.scalars?.n_threads) && <Row k="Threads">{String(mp.scalars.n_threads)}</Row>}
        </div>
      </div>

      <div className="card">
        <h2>Engine log <span className="muted h-sub">last lines the engine wrote</span></h2>
        {mp?.errors?.length > 0 && <Banner kind="error">{mp.errors.slice(-3).join(" · ")}</Banner>}
        {mp?.warnings?.length > 0 && <details><summary className="muted small">{mp.warnings.length} warnings at load</summary>{mp.warnings.slice(-8).map((w: string, i: number) => <div key={i} className="small">{w}</div>)}</details>}
        <pre className="logs">{logs.slice(-40).join("\n") || (ready ? "no log output yet" : "no model is running")}</pre>
      </div>
    </div>
  );
}
