import React, { useEffect, useState } from "react";
import { api } from "../api";
import { Btn } from "../components";
import { pickFolder, isNativeShell } from "../native";

// Model Folders: where NIS looks for models you already have.
// Zero-copy: files stay where they are; NIS only remembers their paths.
const FOLDER_PICKER_HELP =
  "Paste or type a folder path (e.g. D:\\AI\\Models). A native folder picker is not available in the browser view — path entry is direct.";

export function FoldersPanel({ onChange }: { onChange?: () => void }) {
  const [folders, setFolders] = useState<any[]>([]);
  const [downloadDir, setDownloadDir] = useState<string>("");
  const [newPath, setNewPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const d = await api.folders();
      setFolders(d.folders || []);
      setDownloadDir(d.download_dir || "");
    } catch (e: any) { setErr(e.message); }
  };
  useEffect(() => { refresh(); }, []);

  const add = async () => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      await api.addFolder(newPath.trim());
      setNewPath("");
      setMsg("Folder registered — click Scan Folders to discover models (files stay where they are).");
      await refresh();
      onChange?.();
    } catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  };

  const scan = async (id?: string) => {
    setBusy(true); setErr(null); setMsg(null);
    try {
      const r = id ? await api.scanFolder(id) : await api.scanAll();
      setMsg(typeof r.discovered === "number" || r.scans
        ? `Scan complete: ${r.scans ? r.scans.reduce((a: number, s: any) => a + (s.discovered || 0), 0) : r.discovered} model(s) discovered.`
        : "Scan started.");
      await refresh();
      onChange?.();
    } catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  };

  return (
    <div className="folders-panel">
      <details>
        <summary className="muted small">Model Folders ({folders.length}) — where NIS looks for models you already have</summary>
        <div className="card inset" style={{ marginTop: 8 }}>
          {folders.map((f) => (
            <div key={f.id} className="row" style={{ flexWrap: "wrap" }}>
              <input type="checkbox" checked={!!f.enabled} title="enable/disable this search location"
                     onChange={(e) => api.setFolder(f.id, { enabled: e.target.checked }).then(refresh)} />
              <span className="mono small" style={{ flex: 1, minWidth: 200 }} title={f.path}>
                {f.path}{f.recursive ? "" : " (top level only)"}
              </span>
              {!f.accessible && <span className="pill err">INACCESSIBLE</span>}
              <span className="muted small">{f.discovered || 0} found</span>
              <label className="small muted" title="include subfolders">
                <input type="checkbox" checked={!!f.recursive}
                       onChange={(e) => api.setFolder(f.id, { recursive: e.target.checked }).then(refresh)} /> recursive
              </label>
              <Btn onClick={() => scan(f.id)} disabled={busy || !f.enabled}>Rescan</Btn>
              <Btn kind="danger" title="stop looking here; files are NOT touched"
                   onClick={() => api.removeFolder(f.id).then(async (r: any) => { setMsg(r.note); await refresh(); onChange?.(); })}>Remove</Btn>
            </div>
          ))}
          <div className="row">
            <input style={{ flex: 1, minWidth: 240 }} value={newPath} onChange={(e) => setNewPath(e.target.value)}
                   placeholder="Add a folder path, e.g. D:\AI\Models" onKeyDown={(e) => e.key === "Enter" && newPath.trim() && add()}
                   title={FOLDER_PICKER_HELP} />
            {isNativeShell() ? (
              <Btn onClick={async () => {
                const picked = await pickFolder("Select a folder containing models");
                if (picked) { setNewPath(picked); }
              }}>Browse…</Btn>
            ) : null}
            <Btn kind="primary" onClick={add} disabled={busy || !newPath.trim()}>Add Folder</Btn>
            <Btn onClick={() => scan()} disabled={busy || !folders.some((f) => f.enabled)}>Scan Folders</Btn>
          </div>
          <div className="row">
            <span className="row-k">Default download location</span>
            <input style={{ flex: 1, minWidth: 240 }} value={downloadDir}
                   onChange={(e) => setDownloadDir(e.target.value)} />
            {isNativeShell() ? (
              <Btn onClick={async () => {
                const picked = await pickFolder("Select the default download location");
                if (picked) setDownloadDir(picked);
              }}>Browse…</Btn>
            ) : null}
            <Btn onClick={() => api.setDownloadDir(downloadDir).then((r: any) => {
              setMsg(`Downloads will be saved to ${r.download_dir} (${r.free_gib} GiB free).`);
              refresh();
            })}>Save</Btn>
            <span className="muted small">new Hugging Face downloads go here</span>
          </div>
          {err && <div className="banner banner-error">{err}</div>}
          {msg && <div className="banner banner-info">{msg}</div>}
          <div className="muted small">Scans are read-only: files are never moved, modified, or deleted —
            NIS only remembers their paths. Disconnected drives show models as unavailable.</div>
        </div>
      </details>
    </div>
  );
}
