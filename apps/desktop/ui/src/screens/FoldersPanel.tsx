import React, { useEffect, useState } from "react";
import { api, errMsg } from "../api";
import { Banner, Btn } from "../components";
import { chooseFolder, folderWindowFailed } from "../native";

const HELP = "Or type a folder path, for example D:\\AI\\Models. \"Choose folder…\" opens a window to pick it.";

function fmtPath(p: string): string {
  return p.length > 70 ? `…${p.slice(-68)}` : p;
}

// Model Folders: where NIS looks for models you already have.
// Zero-copy: files stay where they are; NIS only remembers their paths.
export function FoldersPanel({ onChange }: { onChange?: () => any }) {
  const [folders, setFolders] = useState<any[]>([]);
  const [downloadDir, setDownloadDir] = useState<string>("");
  const [newPath, setNewPath] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);
  const [forget, setForget] = useState(false);
  const [scanNote, setScanNote] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const d = await api.folders();
      setFolders(d.folders || []);
      setDownloadDir(d.download_dir || "");
    } catch (e) { setErr(errMsg(e)); }
  };
  useEffect(() => { refresh(); }, []);

  const fail = (e: unknown) => setErr(errMsg(e));

  /** A scan runs in the background; follow its progress until it ends. */
  const followScan = async (jobId: string, what: string) => {
    setBusy(jobId);
    setScanNote(`Scanning ${what}…`);
    try {
      for (;;) {
        await new Promise((r) => setTimeout(r, 700));
        const p = await api.scanProgress(jobId);
        if (p.status === "canceled") { setScanNote("Scan canceled."); break; }
        if (!p.running) {
          const found = p.scans ? p.scans.reduce((a: number, s: any) => a + (s.discovered || 0), 0) : (p.discovered || 0);
          const errors = p.scans ? p.scans.flatMap((s: any) => s.errors || []) : (p.errors || []);
          setScanNote(`Scan finished: ${found} new model${found === 1 ? "" : "s"} found.` + (errors.length ? ` ${errors.length} folder${errors.length === 1 ? "" : "s"} could not be read fully.` : ""));
          break;
        }
        if (p.current) setScanNote(`Scanning ${what}… ${p.files_seen || 0} items checked`);
      }
      await refresh();
      onChange?.();
    } catch (e) { fail(e); } finally { setBusy(null); }
  };

  /** Add a folder and look for the models in it straight away — one step, no separate scan. */
  const addAndScan = async (path: string) => {
    setErr(null); setNote(null);
    try {
      const folder = (await api.addFolder(path)).folder;
      await refresh();
      onChange?.();
      await api.scanFolder(folder.id);
      await followScan(`scan-${folder.id}`, fmtPath(folder.path || path));
    } catch (e) { fail(e); setBusy(null); }
  };

  /** "Choose folder…": a window opens; the folder picked there is added and scanned. */
  const choose = async () => {
    setBusy("choose"); setErr(null); setNote(null);
    const choice = await chooseFolder("Select a folder that contains models");
    setBusy(null);
    if (choice.error) { setErr(folderWindowFailed(choice.error)); return; }
    if (choice.path) await addAndScan(choice.path);
  };

  const add = async () => {
    if (!newPath.trim()) return;
    setBusy("add");
    const path = newPath.trim();
    setNewPath("");
    await addAndScan(path);
  };

  const scan = async (id?: string) => {
    setErr(null); setNote(null);
    try {
      const r = id ? await api.scanFolder(id) : await api.scanAll();
      const jobId = id ? `scan-${id}` : "scan-all";
      await followScan(jobId, id ? fmtPath(folders.find((f: any) => f.id === id)?.path || "folder") : "all folders");
    } catch (e) { fail(e); }
  };

  const saveDownloadDir = async (dir?: string) => {
    const target = (dir ?? downloadDir).trim();
    if (!target) return;
    setErr(null); setNote(null);
    try {
      const r = await api.setDownloadDir(target);
      setNote(`New downloads will be saved to ${r.download_dir} (${r.free_gib} GiB free).`);
      await refresh();
    } catch (e) { fail(e); }
  };

  const chooseDownloadDir = async () => {
    setBusy("choose-dir"); setErr(null);
    const choice = await chooseFolder("Select the default download location");
    setBusy(null);
    if (choice.error) { setErr(folderWindowFailed(choice.error)); return; }
    if (choice.path) { setDownloadDir(choice.path); await saveDownloadDir(choice.path); }
  };

  return (
    <details className="card folders-panel" open={!folders.length}>
      <summary className="muted">Model folders ({folders.length}) and download location</summary>
      <div className="card inset" style={{ marginTop: 8 }}>
        {err && <Banner kind="error">{err}</Banner>}
        {note && <Banner kind="info">{note}</Banner>}
        {scanNote && <Banner kind="info">{scanNote}{busy && busy.startsWith("scan") && <Btn onClick={() => api.scanCancel(busy).catch(fail)}>Stop scan</Btn>}</Banner>}
        {busy === "choose" && <Banner kind="info">A folder window is open — pick the folder that contains your models. If you do not see it, look for it in the taskbar.</Banner>}

        {folders.map((f) => (
          <div key={f.id} className="row folder-row">
            <input type="checkbox" checked={!!f.enabled} aria-label={`Use folder ${f.path}`} title="look in this folder"
                   onChange={(e) => api.setFolder(f.id, { enabled: e.target.checked }).then(refresh).catch(fail)} />
            <span className="mono small folder-path" title={f.path}>{fmtPath(f.path)}{f.recursive ? "" : " (top level only)"}</span>
            {!f.accessible && <span className="pill err" title={f.path}>NOT ACCESSIBLE</span>}
            <span className="muted small">{f.discovered || 0} models</span>
            <label className="small muted" title="also look in subfolders">
              <input type="checkbox" checked={!!f.recursive} onChange={(e) => api.setFolder(f.id, { recursive: e.target.checked }).then(refresh).catch(fail)} /> subfolders
            </label>
            <Btn small onClick={() => scan(f.id)} disabled={busy != null || !f.enabled || !f.accessible}>Scan</Btn>
            {removing === f.id ? (
              <>
                <label className="small"><input type="checkbox" checked={forget} onChange={(e) => setForget(e.target.checked)} /> also remove its models from the library</label>
                <Btn small kind="danger" disabled={busy != null} onClick={async () => {
                  setBusy("remove"); setErr(null); setNote(null);
                  try { const r = await api.removeFolder(f.id, forget); setNote(`Folder removed. ${r.note}.`); await refresh(); onChange?.(); } catch (e) { fail(e); } finally { setRemoving(null); setForget(false); setBusy(null); }
                }}>Remove</Btn>
                <Btn small onClick={() => { setRemoving(null); setForget(false); }}>Keep</Btn>
              </>
            ) : (
              <Btn small title="Stop looking in this folder. Files are never touched." onClick={() => setRemoving(f.id)} disabled={busy != null}>Remove</Btn>
            )}
          </div>
        ))}

        <div className="row">
          <span className="row-k">Add a folder</span>
          <Btn kind="primary" onClick={choose} disabled={busy != null} title="Opens a window: pick the folder that contains your models">Choose folder…</Btn>
          <span className="muted small">or paste its path:</span>
          <input style={{ flex: 1, minWidth: 200 }} value={newPath} onChange={(e) => setNewPath(e.target.value)} placeholder="for example D:\AI\Models" aria-label="Folder to add"
                 onKeyDown={(e) => { if (e.key === "Enter" && newPath.trim() && busy == null) add(); }} title={HELP} disabled={busy != null} />
          <Btn onClick={add} disabled={busy != null || !newPath.trim()}>Add</Btn>
          <Btn onClick={() => scan()} disabled={busy != null || !folders.some((f) => f.enabled && f.accessible)}>Scan All</Btn>
        </div>

        <div className="row">
          <span className="row-k">Download location</span>
          <input style={{ flex: 1, minWidth: 200 }} value={downloadDir} onChange={(e) => setDownloadDir(e.target.value)} aria-label="Default download folder" />
          <Btn onClick={chooseDownloadDir} disabled={busy != null} title="Opens a window: pick the folder downloads are saved to">Choose folder…</Btn>
          <Btn onClick={() => saveDownloadDir()} disabled={busy != null || !downloadDir.trim()}>Save</Btn>
          <span className="muted small">new downloads from Find Models are saved here</span>
        </div>

        <div className="muted small">
          Scanning only reads file headers. Files are never moved, modified or deleted — NIS remembers where they are.
          Models on a disconnected drive stay listed and show as unavailable until it is reconnected.
        </div>
      </div>
    </details>
  );
}
