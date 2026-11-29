// Pre-download analysis for Find Models: verdicts, estimates, filters and sorting.
//
// Everything here is a *prediction* made before a model is downloaded, so nothing in
// this module ever labels a number as measured, verified or exact. A prediction is shown
// as a range with its confidence, or not at all when the evidence does not support one.
import { fmtBytes, fmtNum, fmtTokens } from "./api";

export type Verdict = "GOOD FIT" | "HYBRID" | "SLOW EXPECTED" | "PAGING EXPECTED" | "NOT SUPPORTED" | "UNKNOWN"
  | "INSUFFICIENT METADATA";
export const VERDICTS: Verdict[] = ["GOOD FIT", "HYBRID", "SLOW EXPECTED", "PAGING EXPECTED", "NOT SUPPORTED",
  "UNKNOWN", "INSUFFICIENT METADATA"];

/** How sure a prediction is, from how much has actually been measured on this computer. */
export type Confidence = "NONE" | "LOW" | "MEDIUM" | "HIGH";
export function confidenceText(c: string | null | undefined, reason?: string | null): string {
  const name = c === "MEDIUM" ? "some measured evidence" : c === "LOW" ? "little measured evidence"
    : c === "NONE" ? "no measured evidence" : c === "HIGH" ? "strong measured evidence" : "unknown evidence";
  return reason ? `${name}: ${reason}` : name;
}

/** {low, value, high}: the plausible range with a middle estimate. Any part may be null. */
export type Band = { low: number | null; value: number | null; high: number | null } | null | undefined;

export type Mode = "gpu" | "hybrid" | "experts-host" | "experts-host-hybrid" | "cpu";

/** What the control plane concluded about one repository on this computer. */
export type RowAnalysis = {
  verdict?: string | null;
  reasons?: string[] | null;
  decode_tps?: Band;
  speed_provenance?: string | null;
  low_confidence?: boolean | null;
  recommended_file?: string | null;
  file?: {
    name: string; size_bytes: number | null; quant?: string | null; arch?: string | null;
    model_type?: string | null; mode?: string | null; is_split?: boolean | null;
  } | null;
  cpu_capable?: boolean | null;
  fits_selected_context?: boolean | null;
  error?: string | null;
};

export type ResultRow = { repo_id: string; downloads?: number | null; preflight?: RowAnalysis | null };

export type Pill = { text: string; cls: "ok" | "warn" | "err" | "muted" };
type ProvPill = { text: string; cls: string };

const VERDICT_RANK: Record<string, number> = { "GOOD FIT": 0, HYBRID: 1, "SLOW EXPECTED": 2, "PAGING EXPECTED": 3,
  UNKNOWN: 4, "INSUFFICIENT METADATA": 4, "NOT SUPPORTED": 5 };

/** Short, plain-language compatibility category with a colour. */
export function verdictPill(verdict: string | null | undefined): Pill {
  const map: Record<string, Pill> = {
    "GOOD FIT": { text: "GOOD FIT", cls: "ok" },
    HYBRID: { text: "HYBRID", cls: "warn" },
    "SLOW EXPECTED": { text: "SLOW EXPECTED", cls: "warn" },
    // Runnable, but part of it would sit in paged memory: slow, and not the same as "cannot run".
    "PAGING EXPECTED": { text: "WILL PAGE · VERY SLOW", cls: "warn" },
    "NOT SUPPORTED": { text: "NOT SUPPORTED", cls: "err" },
    UNKNOWN: { text: "UNKNOWN", cls: "muted" },
  };
  if (!verdict) return { text: "NOT CHECKED", cls: "muted" };
  return map[verdict] || { text: String(verdict).toUpperCase(), cls: "muted" };
}

/** One sentence a person who knows nothing about inference can act on. */
export function verdictHeadline(verdict: string | null | undefined): string {
  const map: Record<string, string> = {
    "GOOD FIT": "Likely to run well on this computer",
    HYBRID: "Should run, using system memory alongside the graphics card",
    "SLOW EXPECTED": "Should run, but slowly",
    "PAGING EXPECTED": "Should run, but very slowly: part of it has to sit in paged memory",
    "NOT SUPPORTED": "Not able to run on this computer: it needs more memory than it has",
    "INSUFFICIENT METADATA": "Not enough is known about this file's contents to say",
    UNKNOWN: "Not enough is known yet to say",
  };
  return map[verdict || ""] || "Not checked on this computer yet";
}

/** Where a model's parts are computed, in plain words. */
export function executionLabel(mode: string | null | undefined): string | null {
  const map: Record<string, string> = {
    gpu: "Entirely on the graphics card",
    hybrid: "Mostly on the graphics card; some layers in system memory",
    "experts-host": "Main parts on the graphics card; experts in system memory",
    "experts-host-hybrid": "Some layers and the experts in system memory",
    cpu: "On the processor (CPU)",
  };
  return mode ? map[mode] || mode : null;
}

/**
 * How much to trust a speed estimate. A pre-download number is an estimate whatever its
 * basis, so the label always says so; the worst outcome would be reading it as measured.
 */
export function estimateLabel(provenance: string | null | undefined, lowConfidence?: boolean | null): ProvPill {
  const p = (provenance || "").toLowerCase();
  if (!p || p.startsWith("unavail")) return { text: "NO ESTIMATE", cls: "prov-unavail" };
  if (p.startsWith("calibrated") && !lowConfidence) return { text: "ESTIMATE · CALIBRATED", cls: "prov-interp" };
  return { text: "ESTIMATE · LOW CONFIDENCE", cls: "prov-est" };
}

function digits(v: number): number {
  return v < 10 ? 1 : 0;
}

/** "122–305" or "≈ 223": a range when the uncertainty is wide, a single figure when it is narrow. */
export function bandText(band: Band): string | null {
  if (!band || band.low == null || band.high == null) return null;
  if (!(band.low > 0) || !(band.high > 0) || band.high < band.low) return null;
  const narrow = band.high / band.low < 1.15 && band.value != null;
  const v = narrow ? (band.value as number) : null;
  return v != null ? `≈ ${fmtNum(v, digits(v))}` : `${fmtNum(band.low, digits(band.low))}–${fmtNum(band.high, digits(band.high))}`;
}

/** A decode speed for the results list: a range with its unit, or a plain "no estimate". */
export function decodeText(band: Band): string | null {
  const t = bandText(band);
  return t ? `${t} tok/s` : null;
}

export function gib(mib: number | null | undefined): string | null {
  if (mib == null || !Number.isFinite(mib)) return null;
  return `${fmtNum(mib / 1024, mib < 10240 ? 1 : 0)} GiB`;
}

export function reasonsText(reasons: string[] | null | undefined): string | null {
  if (!reasons || !reasons.length) return null;
  return reasons.map((r) => (/^[a-z]/.test(r) ? r.charAt(0).toUpperCase() + r.slice(1) : r).replace(/\.$/, "")).join(". ") + ".";
}

/** The predicted settings in a form a curious user can read; optional detail, not required reading. */
export function settingsText(config: Record<string, any> | null | undefined): string | null {
  if (!config) return null;
  const parts: string[] = [];
  if (config.gpu_layers != null) parts.push(config.gpu_layers === 0 ? "all layers on the CPU" : `${config.gpu_layers} layers on the GPU`);
  if (config.cpu_moe) parts.push("experts in system memory");
  if (config.moe_cache_mib) parts.push(`${config.moe_cache_mib} MiB expert cache`);
  const kv = [config.kv_k, config.kv_v].filter((v: any) => v && v !== "auto");
  if (kv.length) parts.push(`context cache ${[...new Set(kv)].join("/")}`);
  if (config.ubatch != null && config.ubatch !== 512) parts.push(`microbatch ${config.ubatch}`);
  return parts.length ? parts.join(" · ") : null;
}

// ---- context selection (Phase 15 B2-B4) ------------------------------------
/** Every preset a user may choose, up to the backend's own 1M-token limit. */
export const CONTEXT_CHOICES = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

export function contextLabel(tokens: number): string {
  if (tokens === 1048576) return "1M";   // 1,048,576 — NIS's offer ceiling, not a round 1,000,000
  return tokens >= 1024 && tokens % 1024 === 0 ? `${tokens / 1024}K` : fmtTokens(tokens);
}

/** One row of the pre-download context list, as the backend reports it. */
export type ContextOption = { tokens: number; offered?: boolean; feasible?: boolean; verified?: boolean;
                               recommended?: boolean; experimental?: boolean; reason?: string | null };

/**
 * Context lengths the user can select, smallest first. Selection is never
 * truncated because the hardware is slow: an option that does not fit memory is
 * still listed, with its warning. `recommendedContexts` marks what NIS would pick.
 */
export function offeredContexts(options: ContextOption[] | null | undefined): number[] {
  return (options || []).filter((o) => o.offered === true).map((o) => o.tokens).sort((a, b) => a - b);
}

export function recommendedContexts(options: ContextOption[] | null | undefined): number[] {
  return (options || []).filter((o) => o.recommended === true).map((o) => o.tokens).sort((a, b) => a - b);
}

export function contextOption(options: ContextOption[] | null | undefined, tokens: number): ContextOption | null {
  return (options || []).find((o) => o.tokens === tokens) || null;
}

/** A short warning for a selected context: slow, paging, or experimental — or none. */
export function contextWarning(options: ContextOption[] | null | undefined, tokens: number): string | null {
  const o = contextOption(options, tokens);
  if (!o) return null;
  if (o.experimental) return o.reason || "beyond the model's trained context — experimental";
  if (o.feasible === false) return o.reason || "predicted not to fit in memory — it will page and run far slower";
  return null;
}

/** Where the "context" selector starts for a model that has not been looked at yet:
 * the wanted length when it is selectable, otherwise the smallest recommended one. */
export function initialContext(wanted: number, options: ContextOption[] | null | undefined): number {
  const selectable = offeredContexts(options);
  if (!selectable.length) return wanted;
  const recommended = recommendedContexts(options);
  if (recommended.includes(wanted)) return wanted;
  if (selectable.includes(wanted)) return wanted;
  return recommended.find((t) => t >= wanted) || recommended[recommended.length - 1] || selectable[0];
}

// ---- filtering and sorting -------------------------------------------------
export type Match = "all" | "recommended" | "fits_gpu" | "gpu_and_ram" | "cpu" | "context";
export const MATCH_LABELS: Record<Match, string> = {
  all: "All models",
  recommended: "Recommended for my PC",
  fits_gpu: "Fit entirely in the graphics card",
  gpu_and_ram: "Run using graphics card + RAM",
  cpu: "Can run on the CPU alone",
  context: "Support the selected context",
};
export type SortKey = "downloads" | "recommended" | "fastest" | "size";
export const SORT_LABELS: Record<SortKey, string> = {
  downloads: "Most downloaded",
  recommended: "Best fit for my PC",
  fastest: "Likely fastest on my PC",
  size: "Smallest download",
};
export type Filters = { match: Match; maxSizeBytes: number | null; arch: string | null; quant: string | null };

export function matches(row: ResultRow, f: Filters): boolean {
  const a = row.preflight;
  if (f.maxSizeBytes != null && ((a?.file?.size_bytes ?? Infinity) > f.maxSizeBytes)) return false;
  if (f.arch && a?.file?.arch !== f.arch) return false;
  if (f.quant && (a?.file?.quant || "").toUpperCase() !== f.quant.toUpperCase()) return false;
  switch (f.match) {
    case "all": return true;
    case "recommended": return a?.verdict === "GOOD FIT";
    case "fits_gpu": return a?.file?.mode === "gpu";
    case "gpu_and_ram": return !!a?.file?.mode && ["hybrid", "experts-host", "experts-host-hybrid"].includes(a.file.mode as string);
    case "cpu": return a?.cpu_capable === true;
    case "context": return a?.fits_selected_context === true;
  }
}

/** Architectures and quantizations present in the analysed rows, for the filter lists. */
export function facets(rows: ResultRow[]): { arch: string[]; quant: string[] } {
  const uniq = (vals: (string | null | undefined)[]) => Array.from(new Set(vals.filter((v): v is string => !!v))).sort();
  return { arch: uniq(rows.map((r) => r.preflight?.file?.arch)), quant: uniq(rows.map((r) => r.preflight?.file?.quant)) };
}

const unknownLast = <T>(v: T | null | undefined, fallback: number) => (v == null ? fallback : v);

/**
 * Order for a sort key. For the orders that depend on the analysis (fit, speed, size),
 * rows still being analysed keep their relative order at the end: an unknown speed or fit
 * must never rank above a known one by accident. Popularity does not depend on it.
 */
export function sortResults(rows: ResultRow[], sort: SortKey): ResultRow[] {
  const needsAnalysis = sort !== "downloads";
  const known = rows.filter((r) => r.preflight && r.preflight.verdict);
  const pending = rows.filter((r) => !(r.preflight && r.preflight.verdict));
  const byIndex = new Map(rows.map((r, i) => [r, i]));
  const tie = (a: ResultRow, b: ResultRow) => (byIndex.get(a) as number) - (byIndex.get(b) as number);
  const cmp = (a: ResultRow, b: ResultRow): number => {
    const pa = a.preflight || {}, pb = b.preflight || {};
    switch (sort) {
      case "fastest": {
        const d = unknownLast(pb.decode_tps?.value, -1) - unknownLast(pa.decode_tps?.value, -1);
        return d || unknownLast(b.downloads, -1) - unknownLast(a.downloads, -1) || tie(a, b);
      }
      case "size": {
        const d = unknownLast(pa.file?.size_bytes, Infinity) - unknownLast(pb.file?.size_bytes, Infinity);
        return d || tie(a, b);
      }
      case "recommended": {
        const v = unknownLast(VERDICT_RANK[pa.verdict as string], 9) - unknownLast(VERDICT_RANK[pb.verdict as string], 9);
        return v || unknownLast(pb.decode_tps?.value, -1) - unknownLast(pa.decode_tps?.value, -1) || tie(a, b);
      }
      default:
        return unknownLast(b.downloads, -1) - unknownLast(a.downloads, -1) || tie(a, b);
    }
  };
  return [...known, ...pending].sort((a, b) => {
    if (!needsAnalysis) return cmp(a, b);
    const ka = a.preflight && a.preflight.verdict ? 0 : 1, kb = b.preflight && b.preflight.verdict ? 0 : 1;
    return ka - kb || cmp(a, b);
  });
}

/** Speeds at different amounts of filled context, for "what happens with a long conversation". */
export function curvePoints(curve: { occupancy_tokens: number; decode?: Band; analytic_decode?: Band }[] | null | undefined):
  { tokens: number; band: Band }[] {
  return (curve || []).map((c) => ({ tokens: c.occupancy_tokens, band: c.decode || c.analytic_decode }));
}

export function downloadSizeText(bytes: number | null | undefined): string {
  return bytes == null ? "size unknown" : fmtBytes(bytes);
}
