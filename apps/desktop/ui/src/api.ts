// NIS control-plane API client + typed helpers. All values may be null —
// the UI renders null as "unavailable", never as zero.
export const CONTROL = import.meta.env.VITE_NIS_CONTROL || "";

async function j<T = any>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(CONTROL + path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!r.ok) {
    let detail = `${r.status}`;
    try {
      const b = await r.json();
      detail = b.detail || b.error || JSON.stringify(b).slice(0, 300);
    } catch { /* keep status */ }
    throw new Error(detail);
  }
  return r.json();
}

export const api = {
  health: () => j("/api/health"),
  hardware: () => j("/api/hardware"),
  scanHardware: () => j("/api/hardware/scan", { method: "POST" }),
  backends: () => j("/api/backends"),
  catalogSearch: (q: string, limit = 24, sort = "downloads") =>
    j(`/api/catalog/search?q=${encodeURIComponent(q)}&limit=${limit}&sort=${sort}`),
  trending: (limit = 24) => j(`/api/catalog/search?trending=true&limit=${limit}`),
  modelDetail: (repo: string) => j(`/api/catalog/models/${repo}`),
  localModels: () => j("/api/models/local"),
  importModel: (path: string) => j("/api/models/local/import", { method: "POST", body: JSON.stringify({ path }) }),
  compat: (id: string) => j(`/api/models/${id}/compat`),
  downloads: () => j("/api/downloads"),
  enqueueDownload: (repo_id: string, file_name: string, expected_size?: number) =>
    j("/api/downloads", { method: "POST", body: JSON.stringify({ repo_id, file_name, expected_size }) }),
  dlPause: (id: string) => j(`/api/downloads/${id}/pause`, { method: "POST" }),
  dlResume: (id: string) => j(`/api/downloads/${id}/resume`, { method: "POST" }),
  dlCancel: (id: string) => j(`/api/downloads/${id}/cancel`, { method: "POST" }),
  runtimeStart: (body: object) => j("/api/runtime/start", { method: "POST", body: JSON.stringify(body) }),
  runtimeStop: () => j("/api/runtime/stop", { method: "POST" }),
  runtimeStatus: () => j("/api/runtime/status"),
  estimate: (body: object) => j("/api/estimate", { method: "POST", body: JSON.stringify(body) }),
  benchmarks: (artifact_id?: string) =>
    j(`/api/benchmarks${artifact_id ? `?artifact_id=${artifact_id}` : ""}`),
  startBenchmark: (body: object) => j("/api/benchmarks", { method: "POST", body: JSON.stringify(body) }),
  benchmarkStatus: (id: string) => j(`/api/benchmarks/${id}`),
  startOptimize: (body: object) => j("/api/optimize", { method: "POST", body: JSON.stringify(body) }),
  optimizeStatus: (id: string) => j(`/api/optimize/${id}`),
  cancelOptimize: (id: string) => j(`/api/optimize/${id}/cancel`, { method: "POST" }),
  startCompetition: (body: object) => j("/api/competition", { method: "POST", body: JSON.stringify(body) }),
  competitionStatus: (id: string) => j(`/api/competition/${id}`),
  // model library
  folders: () => j("/api/library/folders"),
  addFolder: (path: string, recursive = true) =>
    j("/api/library/folders", { method: "POST", body: JSON.stringify({ path, recursive }) }),
  removeFolder: (id: string) => j(`/api/library/folders/${id}`, { method: "DELETE" }),
  setFolder: (id: string, patch: object) =>
    j(`/api/library/folders/${id}`, { method: "PATCH", body: JSON.stringify(patch) }),
  scanFolder: (id: string) => j(`/api/library/folders/${id}/scan`, { method: "POST" }),
  scanAll: () => j("/api/library/scan-all", { method: "POST" }),
  reveal: (path: string) => j("/api/library/reveal", { method: "POST", body: JSON.stringify({ path }) }),
  setDownloadDir: (path: string) =>
    j("/api/library/download-dir", { method: "POST", body: JSON.stringify({ path }) }),
  enqueueDownloadAt: (repo_id: string, file_name: string, dest_dir: string, expected_size?: number, sha256?: string, kind?: string) =>
    j("/api/downloads", { method: "POST", body: JSON.stringify({ repo_id, file_name, dest_dir, expected_size, sha256, kind }) }),
  refreshAvailability: () => j("/api/library/availability/refresh", { method: "POST" }),
  profiles: () => j("/api/profiles"),
  applyProfile: (id: string) => j(`/api/profiles/${id}/apply`, { method: "POST" }),
  telemetry: () => j("/api/telemetry/current"),
  firstlaunch: () => j("/api/firstlaunch/suggestions"),
  diagnostics: () => j("/api/diagnostics/export"),
};

export function openEventsWs(onFrame: (data: any) => void): WebSocket {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/events`);
  ws.onmessage = (ev) => {
    try { onFrame(JSON.parse(ev.data)); } catch { /* ignore malformed */ }
  };
  return ws;
}

// Provenance presentation: honest labels for measured/interpolated/extrapolated/unavailable
export function provLabel(p: string | null | undefined): { text: string; cls: string } {
  if (!p) return { text: "UNAVAILABLE", cls: "prov-unavail" };
  const s = p.toLowerCase();
  if (s.includes("measured") || s.includes("backend-timing")) return { text: "MEASURED", cls: "prov-measured" };
  if (s.includes("interpolated")) return { text: "INTERPOLATED", cls: "prov-interp" };
  if (s.includes("extrapolated")) return { text: "EXTRAPOLATED · LOW CONF", cls: "prov-extrap" };
  if (s.includes("heuristic") || s.includes("estimated")) return { text: "ESTIMATED", cls: "prov-est" };
  return { text: p.toUpperCase(), cls: "prov-unavail" };
}

export function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function fmtBytes(b: number | null | undefined): string {
  if (b === null || b === undefined) return "—";
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0, v = b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i ? 1 : 0)} ${u[i]}`;
}
