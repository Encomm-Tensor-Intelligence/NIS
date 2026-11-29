import React, { useEffect, useState } from "react";
import { api, errMsg, fmtBytes, usePoll } from "../api";

const ACTIVE = new Set(["running", "pausing", "queued"]);

function fmtEta(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "";
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s left`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min left`;
  return `${(seconds / 3600).toFixed(1)} h left`;
}

function describeStatus(j: any): string {
  switch (j.status) {
    case "done": return "complete";
    case "error": return `failed: ${j.error || "unknown error"}`;
    case "paused": case "pausing": return "paused";
    case "canceled": return "canceled";
    case "queued": return "starting";
    default: return j.expected_size ? fmtBytes(j.expected_size) : "";
  }
}

/**
 * Downloads with real progress, speed and ETA.
 * Polls every second while a transfer is active and slowly when idle.
 */
export function DownloadsPanel({ onChanged }: { onChanged?: () => void }) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [active, setActive] = useState(false);
  const data = usePoll<any>(() => api.downloads(), active ? 1000 : 6000);
  const jobs: any[] = data?.jobs || [];
  const disk = data?.disk;

  useEffect(() => {
    // A transfer that just finished (or failed) changed the library.
    const nowActive = jobs.some((j) => ACTIVE.has(j.status));
    if (nowActive !== active) setActive(nowActive);
  }, [jobs, active]);
  useEffect(() => { if (!active && jobs.length) onChanged?.(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [active]);

  const act = async (j: any, fn: (id: string) => Promise<any>) => {
    setBusy(j.id); setError(null);
    try { await fn(j.id); } catch (e) { setError(errMsg(e)); } finally { setBusy(null); }
  };

  return (
    <div className="card">
      <h2>
        Downloads
        {disk ? <span className="muted h-sub"> {disk.model_file_count} model file{disk.model_file_count === 1 ? "" : "s"} · {fmtBytes(disk.model_bytes)} in {disk.managed_models_dir}</span> : null}
      </h2>
      {error && <div className="banner banner-error" role="alert">{error}</div>}
      {jobs.length === 0 ? <p className="muted">No downloads yet. Files are verified (SHA-256) before they appear in My Models.</p> : jobs.map((j) => (
        <div key={j.id} className="dl-row" role="group" aria-label={`Download ${j.file_name}: ${describeStatus(j)}`}>
          <span className="dl-name" title={`${j.repo_id}/${j.file_name}`}>{j.file_name}</span>
          <div className="dl-bar" aria-hidden="true">
            <div className={j.status === "error" ? "dl-fill-error" : j.status === "done" ? "dl-fill-done" : ""} style={{ width: `${((j.progress || 0) * 100).toFixed(1)}%` }} />
          </div>
          <span className="dl-pct">
            {j.status === "done" ? "100%" : j.status === "error" ? "failed" : `${((j.progress || 0) * 100).toFixed(1)}%`}
          </span>
          <span className="dl-extra small muted">
            {j.status === "running"
              ? [j.bytes_per_second ? `${fmtBytes(j.bytes_per_second)}/s` : "", fmtEta(j.eta_s)].filter(Boolean).join(" · ")
              : describeStatus(j)}
          </span>
          <span className="dl-actions">
            {(j.status === "running" || j.status === "pausing") &&
              <button className="btn btn-small" disabled={busy === j.id} aria-label={`Pause ${j.file_name}`} onClick={() => act(j, api.dlPause)}>Pause</button>}
            {(j.status === "paused" || j.status === "error") &&
              <button className="btn btn-small" disabled={busy === j.id} aria-label={`Resume ${j.file_name}`} onClick={() => act(j, api.dlResume)}>Resume</button>}
            {ACTIVE.has(j.status) &&
              <button className="btn btn-small btn-danger" disabled={busy === j.id} aria-label={`Cancel ${j.file_name}`} onClick={() => act(j, api.dlCancel)}>Cancel</button>}
            {!ACTIVE.has(j.status) && j.status !== "paused" &&
              <button className="btn btn-small" disabled={busy === j.id} aria-label={`Remove ${j.file_name} from this list`} onClick={() => act(j, api.dlForget)}>Dismiss</button>}
          </span>
        </div>
      ))}
    </div>
  );
}
