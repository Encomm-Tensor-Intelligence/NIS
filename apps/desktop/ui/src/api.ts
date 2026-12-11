// NIS control-plane API client + shared helpers. All values may be null —
// the UI renders null as "unavailable", never as zero.
import { useEffect, useRef, useState } from "react";

export const CONTROL = import.meta.env.VITE_NIS_CONTROL || "";

/** Render a server error the way a person can act on it. */
function describe(status: number, body: any): string {
  const detail = body?.detail ?? body?.error ?? body?.message;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail?.problems)) return detail.problems.join("; ");
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc, msg, type}]
    const msgs = detail.map((e: any) => (e?.loc ? `${e.loc.filter((x: any) => x !== "body").join(".")}: ${e.msg}` : e?.msg)).filter(Boolean);
    if (msgs.length) return msgs.join("; ");
  }
  if (detail && typeof detail === "object") {
    const inner = detail.message ?? detail.reason ?? detail.error;
    if (typeof inner === "string") return inner;
    return JSON.stringify(detail).slice(0, 300);
  }
  return body ? JSON.stringify(body).slice(0, 300) : `HTTP ${status}`;
}

/** An API failure that remembers its HTTP status, so a caller can tell "no longer exists" from "not reachable". */
export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function get<T = any>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw Object.assign(new Error(`HTTP ${r.status}`), { status: r.status });
  return r.json();
}
async function j<T = any>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(CONTROL + path, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch (e: any) {
    throw new Error(`NIS is not responding (${e?.message || "network error"})`);
  }
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try {
      msg = describe(r.status, await r.json());
    } catch { /* keep status */ }
    throw new ApiError(msg, r.status);
  }
  return r.json();
}

const post = (path: string, body?: object) =>
  j(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  health: () => j("/api/health"),
  hardware: () => j("/api/hardware"),
  scanHardware: () => post("/api/hardware/scan"),
  backends: () => j("/api/backends"),
  installBackend: (backendId: string, variant?: string) =>
    post(`/api/backends/${backendId}/install`, variant ? { variant } : {}),
  installStatus: (id: string) => j(`/api/backends/install/${id}`),
  attachServer: (backendId: string, baseUrl: string) => post("/api/backends/attach", { backend_id: backendId, base_url: baseUrl }),
  detachServer: (backendId: string) => j(`/api/backends/attach/${backendId}`, { method: "DELETE" }),
  mayaCheck: () => post("/api/backends/maya/check"),
  mayaCheckout: (path: string | null) => post("/api/backends/maya/checkout", { path }),
  settings: () => j("/api/settings"),
  setSettings: (body: object) => post("/api/settings", body),

  // Hugging Face catalog
  catalogSearch: (q: string, limit = 24, sort = "downloads") =>
    j(`/api/catalog/search?q=${encodeURIComponent(q)}&limit=${limit}&sort=${sort}`),
  trending: (limit = 24) => j(`/api/catalog/search?trending=true&limit=${limit}`),
  modelDetail: (repo: string) => j(`/api/catalog/models/${repo}`),
  // Pre-download analysis: reads file headers only (never weights) and predicts fit and speed.
  // `confirm: false` answers from one header read (fast); the UI then refines in the background.
  preflight: (repo: string, context = 8192, file?: string, opts?: { confirm?: boolean }) =>
    j(`/api/catalog/models/${repo}/preflight?context=${context}${file ? `&file=${encodeURIComponent(file)}` : ""}` +
      (opts && opts.confirm === false ? "&confirm=false" : "")),
  // How accurate the pre-download predictions have been on this computer (held out by model).
  predictionValidation: () => j("/api/prediction/validation"),
  preflightBatch: (repos: string[], context = 8192) =>
    j(`/api/catalog/preflight?repos=${repos.map(encodeURIComponent).join(",")}&context=${context}`),

  // local models
  localModels: () => j("/api/models/local"),
  importModel: (path: string) => post("/api/models/local/import", { path }),
  compat: (id: string) => j(`/api/models/${id}/compat`),
  removeModel: (id: string) => j(`/api/models/local/${id}`, { method: "DELETE" }),
  prepare: (id: string, backendId: string) => j(`/api/models/${id}/prepare/${backendId}`),

  // downloads
  downloads: () => j("/api/downloads"),
  enqueueDownload: (repo_id: string, file_name: string, expected_size?: number) =>
    post("/api/downloads", { repo_id, file_name, expected_size }),
  enqueueDownloadAt: (repo_id: string, file_name: string, dest_dir: string, expected_size?: number, sha256?: string, kind?: string) =>
    post("/api/downloads", { repo_id, file_name, dest_dir, expected_size, sha256, kind }),
  dlPause: (id: string) => post(`/api/downloads/${id}/pause`),
  dlResume: (id: string) => post(`/api/downloads/${id}/resume`),
  dlCancel: (id: string) => post(`/api/downloads/${id}/cancel`),
  dlForget: (id: string) => j(`/api/downloads/${id}`, { method: "DELETE" }),

  // model library (folders)
  folders: () => j("/api/library/folders"),
  addFolder: (path: string, recursive = true) => post("/api/library/folders", { path, recursive }),
  // Opens a real Windows folder window; answers with the folder that was selected.
  pickFolder: (title: string) => post("/api/library/pick-folder", { title }),
  removeFolder: (id: string, forget = false) => j(`/api/library/folders/${id}?forget=${forget}`, { method: "DELETE" }),
  setFolder: (id: string, patch: object) => j(`/api/library/folders/${id}`, { method: "PATCH", body: JSON.stringify(patch) }),
  scanFolder: (id: string) => post(`/api/library/folders/${id}/scan`),
  scanAll: () => post("/api/library/scan-all"),
  scanProgress: (jobId: string) => j(`/api/library/scan/${jobId}/progress`),
  scanCancel: (jobId: string) => post(`/api/library/scan/${jobId}/cancel`),
  reveal: (path: string) => post("/api/library/reveal", { path }),
  diskFree: (path: string) => j(`/api/library/disk-free?path=${encodeURIComponent(path)}`),
  setDownloadDir: (path: string) => post("/api/library/download-dir", { path }),
  refreshAvailability: () => post("/api/library/availability/refresh"),

  // conversion
  convertAvailability: (id: string) => j(`/api/models/${id}/convert/ninfer/availability`),
  startConversion: (id: string) => post(`/api/models/${id}/convert/ninfer`),
  convertStatus: (jobId: string) => j(`/api/models/convert/${jobId}`),
  convertCancel: (jobId: string) => post(`/api/models/convert/${jobId}/cancel`),

  // runtime
  runtimeStart: (body: object) => post("/api/runtime/start", body),
  runtimeStop: () => post("/api/runtime/stop"),
  runtimeStatus: () => j("/api/runtime/status"),
  estimate: (body: object) => post("/api/estimate", body),
  // Past optimization runs, newest first (survives restarts; includes failed and interrupted ones).
  optimizeHistory: (artifactId?: string, limit = 30) =>
    j(`/api/optimize/history?limit=${limit}${artifactId ? `&artifact_id=${encodeURIComponent(artifactId)}` : ""}`),

  // benchmarks, competition, optimizer
  benchmarks: (artifact_id?: string) =>
    j(`/api/benchmarks${artifact_id ? `?artifact_id=${artifact_id}` : ""}`),
  startBenchmark: (body: object) => post("/api/benchmarks", body),
  benchmarkStatus: (id: string) => j(`/api/benchmarks/${id}`),
  cancelBenchmark: (id: string) => post(`/api/benchmarks/${id}/cancel`),
  startOptimize: (body: object) => post("/api/optimize", body),
  // Phase 21/22: the installed engines that can run a model, with verified evidence
  // and the recommendation Auto Optimize would follow under the user's preference.
  modelEngines: (id: string, preference?: string) =>
    j(`/api/models/${id}/engines${preference ? `?preference=${encodeURIComponent(preference)}` : ""}`),
  // Phase 22: model residency (what happens to a loaded model nobody is using).
  residency: () => get("/api/runtime/residency"),
  updateNotifications: () => get("/api/backends/update-notifications"),
  runUpdateCheck: () => post("/api/backends/update-check", {}),
  registerLlamaCandidate: (path: string, note?: string) => post("/api/backends/llama-candidates", { path, note }),
  llamaCandidates: () => j("/api/backends/llama-candidates"),
  activateLlamaCandidate: (path: string) => post("/api/backends/llama-candidates/activate", { path }),
  deactivateLlamaCandidate: () => post("/api/backends/llama-candidates/deactivate", {}),
  removeLlamaCandidate: (path: string) => j(`/api/backends/llama-candidates?path=${encodeURIComponent(path)}`, { method: "DELETE" }),
  installStrata: (installDir?: string) => post("/api/backends/strata/install", { install_dir: installDir }),
  strataImportModel: (artifactId: string) => post("/api/backends/strata/import-model", { artifact_id: artifactId }),
  strataUpdateCheck: () => get("/api/backends/strata/update-check"),
  setUpdatePolicy: (engineId: string | null, policy: string) => post("/api/backends/update-policy", { engine_id: engineId, policy }),
  engineManager: () => get("/api/backends/engine-manager"),
  optimizeStatus: (id: string) => j(`/api/optimize/${id}`),
  cancelOptimize: (id: string) => post(`/api/optimize/${id}/cancel`),
  startCompetition: (body: object) => post("/api/competition", body),
  competitionStatus: (id: string) => j(`/api/competition/${id}`),
  cancelCompetition: (id: string) => post(`/api/competition/${id}/cancel`),
  profiles: () => j("/api/profiles"),
  applyProfile: (id: string) => post(`/api/profiles/${id}/apply`),

  telemetry: () => j("/api/telemetry/current"),
  inference: () => j("/api/inference/current"),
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

/**
 * Poll a loader while `enabled`. Overlapping requests are skipped and results from an
 * unmounted component are dropped. The loader is read through a ref so callers may pass
 * an inline closure without restarting the interval every render.
 * A change to `refreshKey` asks for one immediate refresh (for example, a job just finished
 * and the model list should show its result without waiting for the next tick).
 */
export function usePoll<T>(loader: () => Promise<T>, intervalMs: number, enabled = true, refreshKey?: unknown): T | null {
  const [value, setValue] = useState<T | null>(null);
  const ref = useRef(loader);
  ref.current = loader;
  const tickRef = useRef<(() => void) | null>(null);
  useEffect(() => {
    if (!enabled) { tickRef.current = null; return; }
    let alive = true, inFlight = false;
    const tick = async () => {
      if (!alive || inFlight) return;
      inFlight = true;
      try {
        const v = await ref.current();
        if (alive) setValue(v);
      } catch { /* offline: keep the last value */ } finally { inFlight = false; }
    };
    tickRef.current = tick;
    tick();
    const id = setInterval(tick, intervalMs);
    return () => { alive = false; clearInterval(id); tickRef.current = null; };
  }, [intervalMs, enabled]);
  const lastKey = useRef(refreshKey);
  useEffect(() => {
    if (lastKey.current === refreshKey) return;
    lastKey.current = refreshKey;
    tickRef.current?.();
  }, [refreshKey]);
  return value;
}

// ---- presentation helpers ---------------------------------------------------
export type Prov = { text: string; cls: string };

/** Honest labels for measured / interpolated / extrapolated / estimated / unavailable. */
export function provLabel(p: string | null | undefined): Prov {
  if (!p) return { text: "UNAVAILABLE", cls: "prov-unavail" };
  // The leading word is the class. "CALCULATED from measured prefill" is a calculation that
  // happens to contain the word "measured"; labelling it MEASURED would overstate the evidence.
  const head = p.trim().toLowerCase().split(/[\s(·:;,-]+/)[0];
  if (head.startsWith("extrapolat")) return { text: "EXTRAPOLATED · LOW CONF", cls: "prov-extrap" };
  if (head.startsWith("interpolat")) return { text: "INTERPOLATED", cls: "prov-interp" };
  if (head.startsWith("calculat") || head === "exact") return { text: "CALCULATED", cls: "prov-interp" };
  if (head.startsWith("estimat") || head.startsWith("heuristic")) return { text: "ESTIMATED", cls: "prov-est" };
  if (head.startsWith("measur") || head.startsWith("backend")) {
    return { text: p.toLowerCase().includes("live sample") ? "MEASURED · LIVE" : "MEASURED", cls: "prov-measured" };
  }
  if (head.startsWith("unavailab") || head.startsWith("null")) return { text: "UNAVAILABLE", cls: "prov-unavail" };
  return { text: p.toUpperCase(), cls: "prov-unavail" };
}

/**
 * Where a live telemetry reading comes from. A sensor value is a measurement only while the
 * sensor is live; a missing or dropped sensor yields no provenance (shown as UNAVAILABLE).
 */
export function telemetryProv(signal: { status?: string; source?: string; value?: number | null } | null | undefined): string | null {
  if (!signal || signal.value === null || signal.value === undefined || signal.status !== "live") return null;
  return `MEASURED (live sample from ${signal.source || "sensor"})`;
}

export type Pill = { text: string; cls: "ok" | "warn" | "err" | "muted" };

/** Short, plain-language status with a color class. Unknown statuses stay literal. */
export function statusPill(status: string | null | undefined): Pill {
  const map: Record<string, Pill> = {
    VERIFIED_LOCALLY: { text: "VERIFIED HERE", cls: "ok" },
    SUPPORTED_BY_BACKEND_BUT_NOT_TESTED_LOCALLY: { text: "NOT TESTED HERE", cls: "warn" },
    SUPPORTED_UNTESTED: { text: "NOT TESTED HERE", cls: "warn" },
    NEEDS_CONVERSION: { text: "NEEDS CONVERSION", cls: "warn" },
    NEEDS_DOWNLOAD: { text: "DOWNLOAD AVAILABLE", cls: "warn" },
    ACCESSORY: { text: "ACCESSORY", cls: "muted" },
    INCOMPATIBLE: { text: "INCOMPATIBLE", cls: "err" },
    NOT_INSTALLED: { text: "NOT INSTALLED", cls: "muted" },
    MISSING: { text: "NOT INSTALLED", cls: "err" },
    UNKNOWN: { text: "UNKNOWN", cls: "muted" },
    EXPERIMENTAL: { text: "EXPERIMENTAL", cls: "warn" },
    FITS_PREDICTED: { text: "SHOULD FIT", cls: "ok" },
    FITS_WITH_RISK: { text: "FITS · MAY PAGE", cls: "warn" },
    NEEDS_MORE_MEMORY: { text: "WON'T FIT", cls: "err" },
    READY: { text: "READY", cls: "ok" },
    ATTACH_ONLY: { text: "ATTACH ONLY", cls: "warn" },
    ATTACHED: { text: "ATTACHED", cls: "warn" },
    PROBE_FAILED: { text: "PROBE FAILED", cls: "err" },
    BLOCKED_VERIFIED: { text: "BLOCKED", cls: "err" },
    RUNNING: { text: "RUNNING", cls: "warn" },
    COMPLETED_WITH_WINNER: { text: "WINNER VERIFIED", cls: "ok" },
    COMPLETED_BASELINE_RETAINED: { text: "BASELINE KEPT", cls: "ok" },
    COMPLETED_NO_VALID_CANDIDATE: { text: "NO VERIFIED WINNER", cls: "warn" },
    CANCELLED: { text: "CANCELED", cls: "muted" },
    FAILED: { text: "FAILED", cls: "err" },
    INTERRUPTED: { text: "INTERRUPTED", cls: "warn" },
    idle: { text: "NOT RUNNING", cls: "muted" },
    ready: { text: "RUNNING", cls: "ok" },
    loading: { text: "LOADING", cls: "warn" },
    starting: { text: "STARTING", cls: "warn" },
    stopping: { text: "STOPPING", cls: "muted" },
    error: { text: "ERROR", cls: "err" },
    done: { text: "DONE", cls: "ok" },
    running: { text: "RUNNING", cls: "warn" },
    paused: { text: "PAUSED", cls: "muted" },
    canceled: { text: "CANCELED", cls: "muted" },
  };
  if (!status) return { text: "UNKNOWN", cls: "muted" };
  return map[status] || { text: String(status).toUpperCase(), cls: "muted" };
}

export function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toLocaleString(undefined, { maximumFractionDigits: digits });
}

/** Durations in seconds: never "0 s" for something that merely takes less than half a second. */
export function fmtSeconds(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (v > 0 && v < 0.01) return "<0.01";
  return v < 10 ? v.toFixed(2) : v.toLocaleString(undefined, { maximumFractionDigits: 1 });
}

export function fmtBytes(b: number | null | undefined): string {
  if (b === null || b === undefined || Number.isNaN(b)) return "—";
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0, v = b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i ? 1 : 0)} ${u[i]}`;
}

/** Engine build as llama.cpp names it ("12631" -> "b12631"); anything else is shown as recorded. */
export function buildLabel(build: string | number | null | undefined): string {
  if (build === null || build === undefined || build === "") return "";
  const text = String(build);
  return /^\d+$/.test(text) ? `b${text}` : text;
}

/** Token counts in compact form: 4096 -> "4K", 262144 -> "256K". */
export function fmtTokens(n: number | null | undefined): string {
  if (!n) return "—";
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  return fmtNum(n, 0);
}

/** Signed percentage, or null when either side is missing. */
export function pctDelta(estimate: number | null | undefined, baseline: number | null | undefined): number | null {
  if (!estimate || !baseline) return null;
  return (100 * (estimate - baseline)) / baseline;
}

/** "12% faster" / "8% slower" style text for a delta where positive is better. */
export function betterWorse(delta: number | null | undefined, higherIsBetter: boolean): string {
  if (delta === null || delta === undefined || !Number.isFinite(delta)) return "";
  const gain = higherIsBetter ? delta : -delta;
  if (Math.abs(gain) < 2) return "about the same";
  return `${Math.abs(gain).toFixed(0)}% ${gain > 0 ? "better" : "worse"}`;
}

/**
 * The entries a person can run. Vision projectors (mmproj-*.gguf) are accessories that
 * belong beside a model; they are listed separately and never offered as models.
 */
export function runnable(models: any[] | null | undefined): any[] {
  return (models || []).filter((m: any) => m.artifact_kind !== "mmproj");
}

export const accessories = (models: any[] | null | undefined): any[] =>
  (models || []).filter((m: any) => m.artifact_kind === "mmproj");

export function errMsg(e: unknown, fallback = "Unknown error"): string {
  return e instanceof Error ? e.message : typeof e === "string" ? e : fallback;
}

/**
 * A configuration in words. Numbers and flag names mean nothing to most people;
 * what each setting *does* is what the result screen needs to say.
 */
export function describeConfig(cfg: any, backendId?: string): string {
  if (!cfg) return "default settings";
  const llama = !backendId || backendId === "llama.cpp" || backendId === "llamacpp";
  const parts: string[] = [];
  if (backendId === "strata") {
    const args = cfg.extra_args || [];
    const key = args.includes("--mtp") ? "--mtp" : "--draft";
    const index = args.indexOf(key);
    return index < 0 ? "Strata managed placement" : "Strata · " + (key === "--mtp" ? "MTP " : "Drafting ") + args[index+1];
  }
  const gl = cfg.gpu_layers;
  if (llama) {
    // Mirrors the engine adapter: only an explicit null omits -ngl (automatic fit); a missing
    // value runs with the adapter default of 999, i.e. every layer.
    if (gl === null) parts.push("automatic GPU placement");
    else if (gl === undefined || gl >= 999) parts.push("all layers on the GPU");
    else if (gl === 0) parts.push("running on the CPU only");
    else parts.push(`${gl} GPU layer${gl === 1 ? "" : "s"}`);
  }
  if (cfg.cpu_moe) {
    parts.push(llama ? "model experts kept in system RAM"
                     : `experts in system RAM${cfg.expert_host_mib ? ` (${cfg.expert_host_mib} MiB held in RAM)` : ""}`);
  } else if (!llama && cfg.cpu_moe === false) {
    parts.push("experts on the GPU");
  }
  if (cfg.moe_cache_mib) parts.push(`${cfg.moe_cache_mib} MiB GPU expert cache`);
  if (cfg.moe_cache_cpu_share) parts.push(`CPU handles ${Math.round(cfg.moe_cache_cpu_share * 100)}% of uncached expert work`);
  if (!llama && cfg.expert_dma_share != null) parts.push(`GPU handles ${Math.round(cfg.expert_dma_share * 100)}% of uncached expert work`);
  // P0 — a tensor override is a per-region placement (e.g. only the loop-revisited
  // blocks' experts in RAM); say what it is instead of hiding it inside extra args.
  const ot = (cfg.extra_args || []).indexOf("-ot");
  if (ot >= 0 && cfg.extra_args[ot + 1]) parts.push("tensor override: selected expert tensors in RAM (experimental)");
  if ((cfg.extra_args || []).includes("--no-op-offload")) parts.push("host op execution (slower prompt processing)");
  if (!llama && cfg.host_kv_mib) parts.push(`${cfg.host_kv_mib} MiB context cache in RAM`);
  if (cfg.flash_attn === "on") parts.push("flash attention on");
  if (cfg.flash_attn === "off") parts.push("flash attention off");
  if (cfg.kv_k && cfg.kv_k !== "auto") parts.push(`${String(cfg.kv_k).toUpperCase()} context cache`);
  if (cfg.load_mode && cfg.load_mode !== "auto") parts.push(`model pinned in RAM (${cfg.load_mode})`);
  if (cfg.threads) parts.push(`${cfg.threads} CPU threads`);
  if (cfg.parallel_slots > 1) parts.push(`${cfg.parallel_slots} parallel requests`);
  return parts.length ? parts.join(", ") : "default settings";
}

export const OBJECTIVES: { key: string; label: string; detail: string }[] = [
  { key: "balanced", label: "Fastest replies (recommended)", detail: "Least total time to answer a typical request" },
  { key: "speed", label: "Highest generation speed", detail: "Most tokens per second once the answer has started" },
  { key: "prefill", label: "Fastest prompt reading", detail: "Quickest processing of long prompts" },
  { key: "ttft", label: "Quickest first token", detail: "Shortest wait before the answer begins" },
  { key: "max_context", label: "Longest context that stays usable", detail: "Largest conversation size that still answers reliably" },
  { key: "server", label: "Most throughput for parallel requests", detail: "Total tokens per second with several requests at once" },
];

/** The metric each objective is decided on, for honest result wording. */
export const OBJECTIVE_METRIC: Record<string, { label: string; higherIsBetter: boolean }> = {
  balanced: { label: "response time", higherIsBetter: false },
  speed: { label: "generation speed", higherIsBetter: true },
  prefill: { label: "prompt reading speed", higherIsBetter: true },
  ttft: { label: "time to first token", higherIsBetter: false },
  max_context: { label: "context length", higherIsBetter: true },
  server: { label: "combined throughput", higherIsBetter: true },
};
