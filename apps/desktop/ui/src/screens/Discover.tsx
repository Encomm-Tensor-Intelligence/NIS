import React, { useEffect, useRef, useState } from "react";
import { api, fmtBytes } from "../api";
import { Banner, Btn, StatusPill } from "../components";

export function Discover({ onNavigate }: any) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [dls, setDls] = useState<any[]>([]);
  const [trendingMode, setTrendingMode] = useState(false);

  const refreshDls = async () => {
    try { const d = await api.downloads(); setDls(d.jobs || []); } catch { /* */ }
  };
  useEffect(() => { const t = setInterval(refreshDls, 1000); return () => clearInterval(t); }, []);

  const search = async (query: string, trending = false) => {
    setBusy(true); setErr(null); setTrendingMode(trending);
    try {
      const d = trending ? await api.trending() : await api.catalogSearch(query);
      setResults((d.results || []).filter((r: any) => r.repo_id));
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  useEffect(() => { search("", true); }, []);

  const download = async (repo: string, file: any) => {
    try {
      await api.enqueueDownload(repo, file.name, file.size);
      refreshDls();
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <div className="screen">
      <h1>Discover Models <span className="muted h-sub">Hugging Face — metadata via official Hub API</span></h1>
      <div className="search-bar">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search GGUF models (e.g. inkling, qwen3, llama)"
               onKeyDown={(e) => e.key === "Enter" && search(q)} />
        <Btn kind="primary" onClick={() => search(q)} disabled={busy}>{busy ? "…" : "Search"}</Btn>
        <Btn onClick={() => search("", true)}>Trending</Btn>
      </div>
      {err && <Banner kind="error">{err}</Banner>}

      <div className="dl-panel card">
        <h2>Downloads</h2>
        {dls.length === 0 ? <p className="muted">No downloads yet.</p> : dls.map((j) => (
          <div key={j.id} className="dl-row">
            <span className="dl-name">{j.repo_id}/{j.file_name}</span>
            <div className="dl-bar"><div style={{ width: `${((j.progress || 0) * 100).toFixed(1)}%` }} /></div>
            <span className="dl-pct">{j.status === "running" ? `${((j.progress || 0) * 100).toFixed(1)}%` : j.status}</span>
            {j.status === "running" && <Btn onClick={() => api.dlPause(j.id).then(refreshDls)}>⏸</Btn>}
            {j.status === "paused" && <Btn onClick={() => api.dlResume(j.id).then(refreshDls)}>▶</Btn>}
            {(j.status === "running" || j.status === "paused" || j.status === "error") &&
              <Btn kind="danger" onClick={() => api.dlCancel(j.id).then(refreshDls)}>✕</Btn>}
          </div>
        ))}
      </div>

      <div className="card">
        <h2>{trendingMode ? "Trending GGUF repos" : `Results${q ? ` for "${q}"` : ""}`}</h2>
        <table className="tbl">
          <thead><tr><th>Repository</th><th>Downloads</th><th>Likes</th><th>Updated</th><th></th></tr></thead>
          <tbody>
            {results.map((r) => (
              <tr key={r.repo_id}>
                <td className="mono">{r.repo_id}</td>
                <td>{fmtBytes(r.downloads) === "—" ? "—" : r.downloads?.toLocaleString()}</td>
                <td>{r.likes ?? "—"}</td>
                <td className="muted">{(r.last_modified || "").slice(0, 10)}</td>
                <td><Btn onClick={() => onNavigate({ details: r.repo_id })}>Details →</Btn></td>
              </tr>
            ))}
          </tbody>
        </table>
        {!results.length && !busy && <p className="muted">No results.</p>}
      </div>
    </div>
  );
}
