import React, { useEffect, useState } from "react";
import { api, fmtNum } from "../api";
import { Banner, Gauge, Row, StatusPill } from "../components";

export function LiveTelemetry({ tel, runtime }: any) {
  const [metrics, setMetrics] = useState<any>(null);
  const [logs, setLogs] = useState<string[]>([]);
  useEffect(() => {
    const t = setInterval(async () => {
      if (runtime?.state === "ready") {
        try {
          const st = await api.runtimeStatus();
          setMetrics(st.backend_metrics || null);
          setLogs(st.logs_tail || []);
        } catch { /* */ }
      }
    }, 1500);
    return () => clearInterval(t);
  }, [runtime?.state]);

  const s = tel?.signals || {};
  const sig = (k: string) => s[k] || { value: null, status: "unavailable", series: [], unit: "" };
  const kvCells = metrics?.kv_cache_used_cells ? metrics.kv_cache_used_cells[0]?.value : null;
  const kvHits = metrics?.kv_cache_hits_total?.[0]?.value;
  const kvMiss = metrics?.kv_cache_misses_total?.[0]?.value;

  return (
    <div className="screen">
      <h1>Live Telemetry <span className="muted h-sub">every number carries source + freshness; null = sensor unavailable</span></h1>
      <Row k="Runtime"><StatusPill status={runtime?.state} /> {runtime?.port ? `port ${runtime.port}` : ""}</Row>
      <div className="gauges">
        <Gauge label="GPU util" value={sig("gpu_util").value} unit="%" prov={sig("gpu_util").status}
               pct={(sig("gpu_util").value || 0) / 100} series={sig("gpu_util").series} />
        <Gauge label="VRAM used (dedicated)" value={sig("gpu_vram_used_mib").value} unit="MiB" prov={sig("gpu_vram_used_mib").status}
               pct={sig("gpu_vram_used_mib").value && sig("gpu_vram_total_mib").value ? sig("gpu_vram_used_mib").value / sig("gpu_vram_total_mib").value : null}
               series={sig("gpu_vram_used_mib").series} color="#f78166" />
        <Gauge label="CPU util" value={sig("cpu_util").value} unit="%" prov={sig("cpu_util").status}
               pct={(sig("cpu_util").value || 0) / 100} series={sig("cpu_util").series} color="#3fb950" />
        <Gauge label="RAM available" value={sig("ram_available_mib").value} unit="MiB" prov={sig("ram_available_mib").status}
               series={sig("ram_available_mib").series} color="#3fb950" />
        <Gauge label="GPU temp" value={sig("gpu_temp_c").value} unit="°C" prov={sig("gpu_temp_c").status}
               pct={(sig("gpu_temp_c").value || 0) / 100} series={sig("gpu_temp_c").series} color="#d29922" />
        <Gauge label="GPU power" value={sig("gpu_power_w").value} unit="W" prov={sig("gpu_power_w").status}
               pct={(sig("gpu_power_w").value || 0) / 220} series={sig("gpu_power_w").series} color="#8957e5" />
        <Gauge label="GPU clock" value={sig("gpu_clock_mhz").value} unit="MHz" prov={sig("gpu_clock_mhz").status}
               series={sig("gpu_clock_mhz").series} color="#8957e5" />
        <Gauge label="Disk read" value={sig("disk_read_mib_s").value} unit="MiB/s" prov={sig("disk_read_mib_s").status}
               series={sig("disk_read_mib_s").series} color="#a371f7" />
      </div>

      <div className="cols">
        <div className="card">
          <h2>Engine counters <span className="muted h-sub">only what the backend exports</span></h2>
          {metrics ? (
            <>
              <Row k="KV cache cells (used)">{kvCells != null ? fmtNum(kvCells, 0) : <span className="muted">unavailable</span>}</Row>
              <Row k="KV hits / misses">{kvHits != null ? fmtNum(kvHits, 0) : "unavailable"} / {kvMiss != null ? fmtNum(kvMiss, 0) : "unavailable"}</Row>
              <Row k="Tokens processed (total)">{metrics.prompt_tokens_processed_total ? fmtNum(metrics.prompt_tokens_processed_total[0].value, 0) : "unavailable"}</Row>
              <Row k="Tokens predicted (total)">{metrics.tokens_predicted_total ? fmtNum(metrics.tokens_predicted_total[0].value, 0) : "unavailable"}</Row>
              <Row k="Expert-cache stats" >
                <span className="muted">expert hit rate requires backend instrumentation — shown only when exported</span>
              </Row>
            </>
          ) : <p className="muted">Backend not running — engine counters appear while a model is loaded.</p>}
        </div>
        <div className="card">
          <h2>Backend log tail</h2>
          <pre className="logs">{logs.slice(-40).join("\n") || "no logs"}</pre>
        </div>
      </div>
    </div>
  );
}
