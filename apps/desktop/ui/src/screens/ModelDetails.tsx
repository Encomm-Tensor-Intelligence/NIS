import React, { useEffect, useState } from "react";
import { api, fmtBytes } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";

function DestinationPicker({ dest, setDest, sizeBytes }: { dest: string; setDest: (s: string) => void; sizeBytes?: number }) {
  const [free, setFree] = useState<number | null>(null);
  useEffect(() => {
    if (!dest) return;
    let dead = false;
    api.setDownloadDir(dest).then((r: any) => { if (!dead) setFree(r.free_gib); })
      .catch(() => { if (!dead) setFree(null); });
    return () => { dead = true; };
  }, [dest]);
  const needed = sizeBytes ? sizeBytes / 1073741824 : null;
  const enough = free === null || needed === null ? null : free - 1 > needed;
  return (
    <div className="row">
      <span className="row-k">Save to</span>
      <input style={{ flex: 1, minWidth: 220 }} value={dest} onChange={(e) => setDest(e.target.value)} />
      <span className="muted small">
        {free !== null ? `${free} GiB free` : ""}
        {needed !== null && free !== null ? ` · needs ${needed.toFixed(2)} GiB ${enough ? "✓" : "✗ NOT ENOUGH SPACE"}` : ""}
      </span>
    </div>
  );
}

export function ModelDetails({ repoId, goBack, onNavigate }: any) {
  const [detail, setDetail] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [sel, setSel] = useState<any>(null);
  const [dls, setDls] = useState<any[]>([]);
  const [dest, setDest] = useState<string>("");

  const load = async () => {
    setErr(null);
    try {
      const d = await api.modelDetail(repoId);
      if (d.error) setErr(d.error);
      setDetail(d);
      const g = (d.gguf_files || []).slice().sort((a: any, b: any) => (a.size || 0) - (b.size || 0));
      setSel(g[0] || null);
    } catch (e: any) { setErr(e.message); }
    try {
      const fd = await api.folders();
      setDest(fd.download_dir || "");
      setDls(fd.folders || []);
    } catch { /* */ }
  };
  useEffect(() => { load(); }, [repoId]);

  const download = async () => {
    if (!sel) return;
    try {
      const r = await api.enqueueDownloadAt(repoId, sel.name, dest, sel.size, sel.lfs_sha256);
      if (r.reused) {
        setErr(null);
        setReuseMsg(r.note || "identical model already in your library — download skipped");
        return;
      }
      setReuseMsg(null);
      setDls((await api.downloads()).jobs);
    } catch (e: any) { setErr(e.message); }
  };
  const [reuseMsg, setReuseMsg] = useState<string | null>(null);

  const dlFor = (name: string) => dls.find((j) => j.repo_id === repoId && j.file_name === name);

  return (
    <div className="screen">
      <button className="linkbtn" onClick={goBack}>← Back to Discover</button>
      <h1 className="mono">{repoId}</h1>
      {err && <Banner kind="error">{err}</Banner>}
      {detail?.error && <Banner kind="warn">{detail.error}</Banner>}
      {detail && !detail.error && (
        <>
          <div className="cols">
            <div className="card">
              <h2>Repository</h2>
              <Row k="Revision">{detail.sha?.slice(0, 12)}</Row>
              <Row k="Gated">{detail.gated ? "yes — requires token + accepted terms" : "no"}</Row>
              <Row k="GGUF total">{fmtBytes(detail.total_gguf_bytes)}</Row>
              <Row k="Attribution">model card lives on huggingface.co/{repoId} — quality/licensing per its own terms</Row>
              {detail.tags?.length > 0 && (
                <Row k="Tags">{detail.tags.slice(0, 14).join(", ")}</Row>
              )}
            </div>
            <div className="card">
              <h2>Quantized variants <span className="muted h-sub">select a file, review, then download</span></h2>
              <table className="tbl">
                <thead><tr><th>File</th><th>Quant</th><th>Size</th><th></th></tr></thead>
                <tbody>
                  {(detail.gguf_files || []).map((f: any) => (
                    <tr key={f.name} className={sel?.name === f.name ? "tr-active" : ""} onClick={() => setSel(f)}>
                      <td className="mono">{f.name}</td>
                      <td>{f.quant || "?"}{f.is_split ? " · split" : ""}</td>
                      <td>{fmtBytes(f.size)}</td>
                      <td>{dlFor(f.name) ? <StatusPill status={dlFor(f.name).status} /> : null}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {sel && (
                <div style={{ marginTop: 10 }}>
                  <DestinationPicker dest={dest} setDest={setDest} sizeBytes={sel.size} />
                  {reuseMsg && <Banner kind="info">{reuseMsg}</Banner>}
                  <Btn kind="primary" onClick={download}>Download {sel.name} ({fmtBytes(sel.size)})</Btn>
                  <span className="muted" style={{ marginLeft: 8 }}>
                    {sel.size && sel.size > 9e9 ? "large file: needs MoE CPU-expert split on 8 GiB cards (download works independently of run)" : null}
                  </span>
                </div>
              )}
            </div>
          </div>
          {(detail.other_files || []).some((f: any) => f.kind === "mmproj") && (
            <Banner kind="info">
              This repo ships a multimodal projector (mmproj). Vision is NOT enabled until an end-to-end image test
              passes on this machine — text-only behavior is the verified baseline.
            </Banner>
          )}
        </>
      )}
    </div>
  );
}
