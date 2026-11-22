import React from "react";
import { fmtNum, provLabel } from "./api";

export function Sparkline({ data, color = "#58a6ff", height = 36 }: { data: [number, number][]; color?: string; height?: number }) {
  const pts = (data || []).map((d) => d[1]);
  if (!pts.length) return <div className="spark-empty" style={{ height }}>no data</div>;
  const max = Math.max(...pts, 1e-9);
  const min = Math.min(...pts, 0);
  const W = 120, H = height;
  const step = W / Math.max(pts.length - 1, 1);
  const path = pts.map((v, i) => {
    const y = H - ((v - min) / (max - min || 1)) * (H - 4) - 2;
    return `${i === 0 ? "M" : "L"}${(i * step).toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const area = `${path} L${W},${H} L0,${H} Z`;
  return (
    <svg width="100%" height={height} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
      <path d={area} fill={color} opacity="0.15" />
      <path d={path} fill="none" stroke={color} strokeWidth="1.5" />
    </svg>
  );
}

export function Gauge({ label, value, unit, pct, prov, series, color }: {
  label: string; value: number | null; unit: string; pct?: number | null;
  prov?: string | null; series?: [number, number][]; color?: string;
}) {
  const p = provLabel(prov);
  const clamped = pct === null || pct === undefined ? null : Math.max(0, Math.min(1, pct));
  return (
    <div className="gauge card">
      <div className="gauge-head">
        <span className="gauge-label">{label}</span>
        <span className={`prov ${p.cls}`}>{p.text}</span>
      </div>
      <div className="gauge-value">
        <span className="num">{fmtNum(value, 1)}</span>
        <span className="unit">{unit}</span>
      </div>
      <div className="gauge-bar">
        <div className="gauge-bar-fill" style={{ width: `${(clamped ?? 0) * 100}%`, background: color || "#58a6ff" }} />
      </div>
      {series ? <Sparkline data={series} color={color} height={28} /> : null}
    </div>
  );
}

export function StatusPill({ status }: { status: string | null }) {
  const map: Record<string, string> = {
    VERIFIED_LOCALLY: "ok", SUPPORTED_BY_BACKEND_BUT_NOT_TESTED_LOCALLY: "warn",
    READY: "ok", FITS_PREDICTED: "ok", NEEDS_MORE_MEMORY: "err",
    INCOMPATIBLE: "err", UNKNOWN: "muted", EXPERIMENTAL: "warn", idle: "muted",
    ready: "ok", loading: "warn", starting: "warn", error: "err", done: "ok",
  };
  return <span className={`pill ${map[status || "UNKNOWN"] || "muted"}`}>{status || "UNKNOWN"}</span>;
}

export function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return <div className="row"><span className="row-k">{k}</span><span className="row-v">{children}</span></div>;
}

export function Prediction({ label, value, provenance, unit, range }: {
  label: string; value: number | null | undefined; provenance?: string | null; unit: string; range?: [number, number] | null;
}) {
  const p = provLabel(provenance);
  return (
    <div className="pred card">
      <div className="pred-label">{label}</div>
      <div className="pred-value">
        <span className="num">{fmtNum(value, 1)}</span> <span className="unit">{unit}</span>
      </div>
      <div className="pred-foot">
        <span className={`prov ${p.cls}`}>{p.text}</span>
        {range ? <span className="pred-range">obs {fmtNum(range[0], 1)}–{fmtNum(range[1], 1)}</span> : null}
      </div>
    </div>
  );
}

export function Btn({ onClick, children, kind = "default", disabled, title }: {
  onClick?: () => void; children: React.ReactNode; kind?: "default" | "primary" | "danger";
  disabled?: boolean; title?: string;
}) {
  return (
    <button className={`btn btn-${kind}`} onClick={onClick} disabled={disabled} title={title}>
      {children}
    </button>
  );
}

export function Banner({ kind, children }: { kind: "info" | "warn" | "error"; children: React.ReactNode }) {
  return <div className={`banner banner-${kind}`}>{children}</div>;
}
