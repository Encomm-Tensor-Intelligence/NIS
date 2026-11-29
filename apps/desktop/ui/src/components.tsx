import React from "react";
import { fmtNum, provLabel, statusPill } from "./api";

export function Sparkline({ data, color = "#58a6ff", height = 36 }: { data: [number, number][]; color?: string; height?: number }) {
  const pts = (data || []).map((d) => d[1]);
  if (!pts.length) return <div className="spark-empty" style={{ height }}>no data yet</div>;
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
    <svg width="100%" height={height} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
      <path d={area} fill={color} opacity="0.15" />
      <path d={path} fill="none" stroke={color} strokeWidth="1.5" />
    </svg>
  );
}

export function Gauge({ label, value, unit, pct, prov, series, color, max }: {
  label: string; value: number | null; unit: string; pct?: number | null; max?: number | null;
  prov?: string | null; series?: [number, number][]; color?: string;
}) {
  const p = provLabel(prov);
  // The bar is only drawn against a real limit; a missing limit leaves it empty rather than fake-full.
  const ratio = pct !== undefined && pct !== null ? pct : max && value != null ? value / max : null;
  const clamped = ratio === null ? null : Math.max(0, Math.min(1, ratio));
  return (
    <div className="gauge card" role="group" aria-label={label}>
      <div className="gauge-head">
        <span className="gauge-label">{label}</span>
        <span className={`prov ${p.cls}`}>{p.text}</span>
      </div>
      <div className="gauge-value">
        <span className="num">{fmtNum(value, 1)}</span>
        <span className="unit">{unit}</span>
      </div>
      <div className="gauge-bar" aria-hidden="true">
        <div className="gauge-bar-fill" style={{ width: `${(clamped ?? 0) * 100}%`, background: color || "#58a6ff" }} />
      </div>
      {series ? <Sparkline data={series} color={color} height={28} /> : null}
    </div>
  );
}

export function StatusPill({ status, title }: { status: string | null | undefined; title?: string }) {
  const p = statusPill(status);
  return <span className={`pill ${p.cls}`} title={title || (status && status !== p.text ? status : undefined)}>{p.text}</span>;
}

/** A provenance chip, or nothing at all when there is no provenance to show. */
export function Prov({ p }: { p: string | null | undefined }) {
  const x = provLabel(p);
  return <span className={`prov ${x.cls}`}>{x.text}</span>;
}

export function Row({ k, children }: { k: React.ReactNode; children: React.ReactNode }) {
  return <div className="row"><span className="row-k">{k}</span><span className="row-v">{children}</span></div>;
}

export function Prediction({ label, value, provenance, unit, range, format }: {
  label: string; value: number | null | undefined; provenance?: string | null; unit: string;
  range?: [number, number] | null; format?: (v: number) => string;
}) {
  const p = provLabel(provenance);
  return (
    <div className="pred card">
      <div className="pred-label">{label}</div>
      <div className="pred-value">
        <span className="num">{format ? format(value as number) : fmtNum(value, 1)}</span> <span className="unit">{unit}</span>
      </div>
      <div className="pred-foot">
        <span className={`prov ${p.cls}`}>{p.text}</span>
        {range ? <span className="pred-range">likely {fmtNum(range[0], 1)}–{fmtNum(range[1], 1)}</span> : null}
      </div>
    </div>
  );
}

/** One measured headline number: value, caption, and where the number came from. */
export function Stat({ value, label, prov, hint, accent }: {
  value: React.ReactNode; label: string; prov?: string | null; hint?: React.ReactNode; accent?: string;
}) {
  return (
    <div className="opt-stat">
      <span className="num" style={accent ? { color: accent } : undefined}>{value}</span>
      <span className="lbl">{label}</span>
      {prov !== undefined ? <Prov p={prov} /> : null}
      {hint ? <span className="stat-hint">{hint}</span> : null}
    </div>
  );
}

export function Btn({ onClick, children, kind = "default", disabled, title, small, ariaLabel }: {
  onClick?: () => void; children: React.ReactNode; kind?: "default" | "primary" | "danger";
  disabled?: boolean; title?: string; small?: boolean; ariaLabel?: string;
}) {
  return (
    <button
      className={`btn btn-${kind}${small ? " btn-small" : ""}`}
      onClick={onClick} disabled={disabled} title={title} aria-label={ariaLabel}
    >
      {children}
    </button>
  );
}

export function Banner({ kind, children }: { kind: "info" | "warn" | "error" | "success"; children: React.ReactNode }) {
  return <div className={`banner banner-${kind}`} role={kind === "error" ? "alert" : "status"}>{children}</div>;
}

/**
 * Last line of defense: a rendering error in one screen must not blank the whole app.
 * Shows what happened in plain words and offers a way back, instead of an empty page.
 */
export class ErrorBoundary extends React.Component<{ children: React.ReactNode; onReset?: () => void }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error("NIS screen failed to render", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="card" role="alert">
        <h2>Something went wrong on this screen</h2>
        <p className="small">
          NIS itself and any running model are unaffected. Your models and saved settings are safe.
        </p>
        <pre className="logs">{String(this.state.error.message || this.state.error)}</pre>
        <div className="toolbar">
          <Btn kind="primary" onClick={() => { this.setState({ error: null }); this.props.onReset?.(); }}>Go back to the start screen</Btn>
          <Btn onClick={() => location.reload()}>Reload the app</Btn>
        </div>
      </div>
    );
  }
}

/**
 * Pipeline progress: six named stages, each done, active or pending.
 * The active one shows what is happening right now.
 */
export function StageBar({ stages }: { stages: { label: string; state: "done" | "active" | "pending"; note?: React.ReactNode }[] }) {
  return (
    <ol className="stages" aria-label="Progress">
      {stages.map((s, i) => (
        <li key={s.label} className={`stage stage-${s.state}`} aria-current={s.state === "active" ? "step" : undefined}>
          <span className="stage-dot" aria-hidden="true">{s.state === "done" ? "✓" : i + 1}</span>
          <span className="stage-body">
            <span className="stage-label">{s.label}</span>
            {s.state === "active" && s.note ? <span className="stage-note">{s.note}</span> : null}
          </span>
        </li>
      ))}
    </ol>
  );
}
