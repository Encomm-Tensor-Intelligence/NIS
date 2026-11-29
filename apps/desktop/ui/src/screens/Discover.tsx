import React, { useEffect, useMemo, useRef, useState } from "react";
import { api, errMsg, fmtBytes, usePoll } from "../api";
import { Banner, Btn } from "../components";
import { chooseFolder, folderWindowFailed } from "../native";
import { CONTEXT_CHOICES, MATCH_LABELS, SORT_LABELS, decodeText, facets, gib, matches, sortResults,
         verdictHeadline, verdictPill } from "../preflight";
import type { Filters, Match, RowAnalysis, SortKey } from "../preflight";
import { DownloadsPanel } from "./DownloadsPanel";

// Find Models: search Hugging Face for GGUF (and ninfer) repositories.
//
// Before anything is downloaded, each result is checked against this computer: the
// control plane reads the model's file header (a few MiB, never the weights) and predicts
// whether it fits and how fast it runs. Those are estimates and are labelled as such.
const SIZE_LIMITS: [string, number | null][] = [
  ["Any size", null], ["Up to 2 GB", 2 * 1e9], ["Up to 4 GB", 4 * 1e9], ["Up to 8 GB", 8 * 1e9],
  ["Up to 16 GB", 16 * 1e9], ["Up to 32 GB", 32 * 1e9],
];
const BATCH = 4;                       // repositories analysed per request (the server caps this too)
const IN_FLIGHT = 1;                   // the work is processor-bound: more at once only queues

export function Discover({ onNavigate }: any) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState([] as any[]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [trendingMode, setTrendingMode] = useState(false);
  const [searched, setSearched] = useState(false);

  // Pre-download analysis of the results on this computer.
  const [analysis, setAnalysis] = useState<Record<string, RowAnalysis>>({});
  const [analysing, setAnalysing] = useState(false);
  const [analysisNote, setAnalysisNote] = useState<string | null>(null);
  const [ctx, setCtx] = useState(8192);
  const [sort, setSort] = useState<SortKey>("recommended");
  const [match, setMatch] = useState<Match>("all");
  const [maxSize, setMaxSize] = useState<number | null>(null);
  const [arch, setArch] = useState<string | null>(null);
  const [quant, setQuant] = useState<string | null>(null);
  const hardware = usePoll<any>(() => api.hardware(), 60000);
  // What has actually been measured here. Fetched rarely; null while loading or unavailable.
  const accuracy = usePoll<any>(() => api.predictionValidation().catch(() => null), 300000);

  // First run: this is the screen a new install opens on, so it is where "how do I get a
  // model" has to be. The card leaves on its own once the library has anything in it.
  const library = usePoll<any[]>(() => api.localModels(), 8000);
  const suggestions = usePoll<any>(() => api.firstlaunch().catch(() => null), 60000);
  const firstRun = suggestions && typeof suggestions === "object" ? suggestions : null;
  const emptyLibrary = Array.isArray(library) && library.length === 0;
  const modelFolders: any[] = (firstRun?.model_folder_candidates || []).filter((c: any) => c.likely_models);
  const [adding, setAdding] = useState<string | null>(null);
  const [folderErr, setFolderErr] = useState<string | null>(null);

  const addFolder = async (path: string) => {
    setAdding(path); setFolderErr(null);
    try {
      const folder = await api.addFolder(path);
      await api.scanFolder(folder.folder.id);           // reads file headers only; runs in the background
      onNavigate("mymodels");
    } catch (e) { setFolderErr(`${path} could not be added: ${errMsg(e)}`); } finally { setAdding(null); }
  };

  /** "Choose folder…": a window opens; the folder picked there is added and scanned. */
  const choose = async () => {
    setAdding("choose"); setFolderErr(null);
    const choice = await chooseFolder("Select a folder that contains models");
    setAdding(null);
    if (choice.error) { setFolderErr(folderWindowFailed(choice.error)); return; }
    if (choice.path) await addFolder(choice.path);
  };

  const search = async (query: string, trending = false) => {
    setBusy(true); setErr(null); setTrendingMode(trending);
    try {
      const d = trending ? await api.trending() : await api.catalogSearch(query);
      const rows = (d.results || []).filter((r: any) => r.repo_id);
      setResults(rows);
      if (!rows.length) setErr(d.results?.[0]?.error || "No results. Hugging Face may be unreachable or returned nothing for this search.");
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); setSearched(true); }
  };

  // Analyse the results a few at a time, so the list fills in progressively and a long
  // result list never becomes one large remote sweep. A new search or another context
  // cancels the run in flight; each request is bounded server-side.
  const idsKey = results.map((r: any) => r.repo_id).join("\n");
  const requestRef = useRef(0);
  useEffect(() => {
    const ids = idsKey ? idsKey.split("\n") : [];
    const request = ++requestRef.current;
    setAnalysis({});
    if (!ids.length) return;
    let dead = false;
    setAnalysing(true); setAnalysisNote(null);
    (async () => {
      // A few batches are requested at the same time; each row appears as soon as its own
      // batch answers, so the list fills in from the top.
      const batches: string[][] = [];
      for (let i = 0; i < ids.length; i += BATCH) batches.push(ids.slice(i, i + BATCH));
      let next = 0;
      const worker = async () => {
        while (!dead) {
          const i = next++;
          if (i >= batches.length) return;
          const d = await api.preflightBatch(batches[i], ctx);
          if (dead) return;
          const got: Record<string, RowAnalysis> = {};
          for (const r of d.results || []) got[r.repo_id] = r;
          setAnalysis((prev) => ({ ...prev, ...got }));
        }
      };
      try {
        await Promise.all(Array.from({ length: Math.min(IN_FLIGHT, batches.length) }, worker));
      } catch (e) {
        if (!dead) setAnalysisNote(`Models could not be checked against this computer: ${errMsg(e)}`);
      } finally {
        if (!dead) setAnalysing(false);
      }
    })();
    return () => { dead = true; if (requestRef.current === request) setAnalysing(false); };
  }, [idsKey, ctx]);

  const rows = useMemo(() => results.map((r: any) => ({ ...r, preflight: analysis[r.repo_id] || null })), [results, analysis]);
  const filters: Filters = { match, maxSizeBytes: maxSize, arch, quant };
  const shown = useMemo(() => sortResults(rows.filter((r) => matches(r, filters)), sort), [rows, filters, sort]);
  const { arch: archs, quant: quants } = useMemo(() => facets(rows), [rows]);
  const gpu = hardware?.gpus?.[0];

  const verdictCell = (a: RowAnalysis | null | undefined, repoId: string) => {
    if (!a) return <span className="muted small">checking…</span>;
    const p = verdictPill(a.verdict);
    const speed = decodeText(a.decode_tps);
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 3, alignItems: "flex-start" }}>
        <span className={`pill ${p.cls}`} title={a.reasons?.join(" ")}>{p.text}</span>
        {speed ? (
          <span className="small" title="An estimate made before download, never a measurement">
            ≈ {speed} <span className="muted">{a.low_confidence === false ? "estimate" : "estimate · low confidence"}</span>
          </span>
        ) : <span className="muted small">{a.verdict && a.verdict !== "NOT SUPPORTED" && a.verdict !== "UNKNOWN" ? "no speed estimate" : verdictHeadline(a.verdict)}</span>}
      </div>
    );
  };

  return (
    <div className="screen">
      <h1>Find Models <span className="muted h-sub">search Hugging Face for models you can run here</span></h1>

      {emptyLibrary && firstRun && (
        <div className="card opt-card">
          <div className="opt-title">Welcome — get your first model running on this computer</div>
          <ol style={{ margin: "0 0 8px 18px", fontSize: 13 }}>
            <li>
              Already keep models in a folder?{" "}
              <Btn kind="primary" onClick={choose} disabled={!!adding} title="Opens a window: pick the folder that contains your models">
                {adding === "choose" ? "Folder window is open…" : "Choose folder…"}
              </Btn>
              {" "}Files stay where they are; NIS only reads them. You can also <Btn onClick={() => onNavigate("mymodels")}>open My Models</Btn>.
            </li>
            {modelFolders.map((c) => (
              <li key={c.path} style={{ marginTop: 6 }}>
                Models were found in <span className="mono small">{c.path}</span>{" "}
                <Btn kind="primary" onClick={() => addFolder(c.path)} disabled={!!adding}>
                  {adding === c.path ? "Adding…" : "Add this folder"}
                </Btn>
              </li>
            ))}
            <li style={{ marginTop: 6 }}>Or search Hugging Face below. Before you download anything, NIS tells you whether a model should run on this computer and about how fast.</li>
          </ol>
          {firstRun.suggested_download_dir && <div className="muted small">Downloads are saved to {firstRun.suggested_download_dir}.</div>}
          {firstRun.gpu && <div className="muted small">Graphics card found: {firstRun.gpu}. Auto Optimize later measures what runs best on it.</div>}
        </div>
      )}
      {folderErr && <Banner kind="error">{folderErr}</Banner>}

      <div className="search-bar">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search by name (for example: qwen3, llama, inkling, gemma)" aria-label="Search models"
               onKeyDown={(e) => { if (e.key === "Enter" && q.trim()) search(q.trim()); }} />
        <Btn kind="primary" onClick={() => search(q.trim())} disabled={busy || !q.trim()}>{busy ? "Searching…" : "Search"}</Btn>
        <Btn onClick={() => search("", true)} disabled={busy}>Popular</Btn>
      </div>
      {err && <Banner kind={searched && !busy && results.length === 0 && err.includes("unreachable") ? "error" : "info"}>{err}</Banner>}

      {results.length > 0 && (
        <div className="card">
          <div className="opt-title" style={{ marginBottom: 6 }}>
            Checked on this computer
            {gpu ? <span className="muted h-sub" style={{ marginLeft: 8 }}>{gpu.name} · {gib(gpu.vram_total_mib)} graphics memory · {gib(hardware.ram_total_mib)} RAM</span>
                  : <span className="muted h-sub" style={{ marginLeft: 8 }}>no graphics card detected · {gib(hardware?.ram_total_mib)} RAM</span>}
          </div>
          <div className="muted small" style={{ marginBottom: 8 }}>
            {analysing ? "Reading each model's file details (a few MB, never the model itself)…" : "Decided from each model's file details before download — nothing is downloaded to do this."}
            {" "}These are estimates: the real speed is measured by Auto Optimize after download. Speed is not intelligence — a faster model is not a smarter one.
          </div>
          {analysisNote && <Banner kind="info">{analysisNote}</Banner>}
          {accuracy?.statement && (
            <div className="muted small" style={{ marginBottom: 8 }} title="Measured by predicting each recorded run from other models' runs only">
              How accurate are these estimates on this computer? {accuracy.statement}
            </div>
          )}
          <div className="row" style={{ flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
            <label className="small">Context{" "}
              <select value={ctx} onChange={(e) => setCtx(Number(e.target.value))} aria-label="Context length">
                {CONTEXT_CHOICES.map((c) => <option key={c} value={c}>{c >= 1024 ? `${c / 1024}K` : c} tokens</option>)}
              </select>
            </label>
            <label className="small">Show{" "}
              <select value={match} onChange={(e) => setMatch(e.target.value as Match)} aria-label="Filter models">
                {(Object.keys(MATCH_LABELS) as Match[]).map((m) => <option key={m} value={m}>{MATCH_LABELS[m]}</option>)}
              </select>
            </label>
            <label className="small">Sort{" "}
              <select value={sort} onChange={(e) => setSort(e.target.value as SortKey)} aria-label="Sort models">
                {(Object.keys(SORT_LABELS) as SortKey[]).map((s) => <option key={s} value={s}>{SORT_LABELS[s]}</option>)}
              </select>
            </label>
            <label className="small">Download size{" "}
              <select value={maxSize ?? ""} onChange={(e) => setMaxSize(e.target.value ? Number(e.target.value) : null)} aria-label="Download size">
                {SIZE_LIMITS.map(([label, v]) => <option key={label} value={v ?? ""}>{label}</option>)}
              </select>
            </label>
            <label className="small">Architecture{" "}
              <select value={arch ?? ""} onChange={(e) => setArch(e.target.value || null)} aria-label="Architecture">
                <option value="">Any</option>
                {archs.map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            </label>
            <label className="small">Version{" "}
              <select value={quant ?? ""} onChange={(e) => setQuant(e.target.value || null)} aria-label="Quantization">
                <option value="">Any</option>
                {quants.map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </label>
            <span className="muted small" style={{ alignSelf: "center" }}>{shown.length} of {results.length} models</span>
          </div>
        </div>
      )}

      <div className="card">
        <h2>{trendingMode ? "Popular model repositories" : `Results${q ? ` for "${q}"` : ""}`} <span className="muted h-sub">open a repository to see the recommended version, speed estimate and download size</span></h2>
        {results.length === 0 && !busy && !err && <p className="muted">Type a name and search, or browse popular models.</p>}
        {results.length > 0 && shown.length === 0 && <p className="muted">No model matches these filters. Choose "All models" to see every result.</p>}
        {shown.length > 0 && (
          <table className="tbl">
          <thead><tr><th>Repository</th><th>On this computer</th><th>Download</th><th>License</th><th>Downloads</th><th></th></tr></thead>
          <tbody>
            {shown.map((r: any) => {
              const a = r.preflight as RowAnalysis | null;
              return (
                <tr key={r.repo_id}>
                  <td className="mono">{r.repo_id}{r.gated ? <span className="pill warn" style={{ marginLeft: 8 }} title="Requires accepting the publisher's terms">GATED</span> : null}
                    {a?.file?.arch ? <div className="muted small">{a.file.arch}{a.file.is_split ? " · split file" : ""}</div> : null}</td>
                  <td>{verdictCell(a, r.repo_id)}</td>
                  <td className="small">{a?.file?.size_bytes ? fmtBytes(a.file.size_bytes) : <span className="muted">{a ? "—" : "…"}</span>}
                    {a?.file?.quant ? <div className="muted">{a.file.quant}</div> : null}</td>
                  <td className="small">{r.license || <span className="muted">not declared</span>}</td>
                  <td>{r.downloads != null ? r.downloads.toLocaleString() : "—"}</td>
                  {/* Never disabled: a model expected to run slowly, or not at all, may still be downloaded. */}
                  <td><Btn onClick={() => onNavigate({ details: r.repo_id })}>Details</Btn></td>
                </tr>
              );
            })}
          </tbody>
        </table>
        )}
      </div>
      <DownloadsPanel />
    </div>
  );
}
