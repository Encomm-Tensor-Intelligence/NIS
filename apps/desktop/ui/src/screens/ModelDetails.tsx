import React, { useEffect, useRef, useState } from "react";
import { api, errMsg, fmtBytes, fmtSeconds } from "../api";
import { Banner, Btn, Row } from "../components";
import { bandText, confidenceText, contextLabel, contextOption, contextWarning, executionLabel, gib,
         offeredContexts, reasonsText, recommendedContexts, settingsText,
         verdictHeadline, verdictPill } from "../preflight";
import type { Band } from "../preflight";
import { DownloadsPanel } from "./DownloadsPanel";

/** Choose where a file is saved. Looking up free space never creates anything. */
function DestinationPicker({ dest, setDest, sizeBytes }: { dest: string; setDest: (s: string) => void; sizeBytes?: number }) {
  const [free, setFree] = useState<number | null>(null);
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => {
    const p = dest.trim();
    if (!p) { setFree(null); setNote(null); return; }
    let dead = false;
    const t = setTimeout(() => {
      api.diskFree(p)
        .then((r) => { if (dead) return; setFree(r.free_gib ?? null); setNote(r.exists ? (r.is_dir === false ? "this path is a file, not a folder" : null) : (r.note || "the folder will be created")); })
        .catch(() => { if (!dead) { setFree(null); setNote("free space unknown for this location"); } });
    }, 300);
    return () => { dead = true; clearTimeout(t); };
  }, [dest]);
  const needed = sizeBytes ? sizeBytes / 1073741824 : null;
  const enough = free === null || needed === null ? null : free - 1 > needed;
  return (
    <div className="row">
      <span className="row-k">Save to</span>
      <input style={{ flex: 1, minWidth: 220 }} value={dest} onChange={(e) => setDest(e.target.value)} aria-label="Download folder" />
      <span className="muted small" aria-live="polite">
        {free !== null ? `${free} GiB free` : note || ""}
        {needed !== null && free !== null ? ` · needs ${needed.toFixed(2)} GiB ${enough ? "" : "· NOT ENOUGH SPACE"}` : ""}
        {note && free !== null ? ` · ${note}` : ""}
      </span>
    </div>
  );
}

type Analysis = any;

/** Vision projectors and calibration data ship beside a model; they are not versions of it. */
function isAuxFile(name: string): boolean {
  return /^(imatrix|mmproj)([._-]|$)/i.test(name.split("/").pop() || name);
}

function Speed({ label, band, hint }: { label: string; band: Band; hint?: string }) {
  const text = bandText(band);
  return (
    <Row k={label}>
      {text ? <span className="num">{text}</span> : <span className="muted">no estimate yet</span>}
      <span className="muted small" style={{ marginLeft: 6 }}>{hint}</span>
    </Row>
  );
}

function Confidence({ speed }: { speed: any }) {
  const p = (speed?.provenance || "").toLowerCase();
  const support = speed?.confidence
    ? <span className="muted small" style={{ marginLeft: 8 }}>Confidence {confidenceText(speed.confidence, speed.confidence_reason)}.</span> : null;
  const cls = p.startsWith("calibrated") && !speed.low_confidence ? "prov prov-interp" : p.startsWith("unavail") || !p ? "prov prov-unavail" : "prov prov-est";
  const text = p.startsWith("calibrated") && !speed.low_confidence ? "ESTIMATE · CALIBRATED"
    : p.startsWith("unavail") || !p ? "NO ESTIMATE" : "ESTIMATE · LOW CONFIDENCE";
  return (
    <div style={{ marginTop: 8 }}>
      <span className={cls}>{text}</span>
      <span className="muted small" style={{ marginLeft: 8 }}>
        {speed?.basis ? reasonsText([speed.basis]) : "the speed of this model has not been measured on this computer"}
      </span>
      {support}
    </div>
  );
}

function qualityNote(bpw: number | null | undefined): string | null {
  if (bpw == null) return null;
  if (bpw >= 14) return "full precision";
  if (bpw >= 8) return "very high quality";
  if (bpw >= 5.5) return "high quality";
  if (bpw >= 4) return "standard quality";
  if (bpw >= 3) return "more compressed";
  return "heavily compressed";
}

export function ModelDetails({ repoId, goBack, onNavigate }: any) {
  const [detail, setDetail] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [pre, setPre] = useState<Analysis | null>(null);
  const [ctx, setCtx] = useState<number | null>(null);
  const [dest, setDest] = useState<string>("");
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const requestRef = useRef(0);
  const preRef = useRef<Analysis | null>(null);   // the last analysis received
  const pickRef = useRef<string | null>(null);      // the file the user chose, if any

  /** Ask for the pre-download analysis of one file (or of the recommended one) at a context. */
  const analyse = async (context: number, file?: string, confirm = true) => {
    const request = ++requestRef.current;
    setChecking(true);
    try {
      const r = await api.preflight(repoId, context, file, { confirm });
      if (requestRef.current !== request) return;
      setPre(r);
      preRef.current = r;
      // From now on the analysis sticks to the file being shown, whatever the context.
      pickRef.current = r?.preview?.name || null;
      // The requested context stays selected (it is always analyzed as requested);
      // only a first view with no explicit choice starts from the recommendation.
      if (r?.preview && ctx == null) {
        const recommended = recommendedContexts(r.preview.context_options);
        const selectable = offeredContexts(r.preview.context_options);
        setCtx(selectable.includes(context) ? context
          : (recommended.find((t: number) => t >= context) || recommended[recommended.length - 1] || 8192));
      }
    } catch (e) { if (requestRef.current === request) setErr(errMsg(e)); }
    finally { if (requestRef.current === request) setChecking(false); }
  };

  const load = async () => {
    setErr(null); setNote(null); setPre(null); setCtx(null);
    try {
      const d = await api.modelDetail(repoId);
      setDetail(d);
      if (!d.error) {
        // First answer from one header read, then refine with the recommended file's own header.
        await analyse(8192, undefined, false);
        const first = preRef.current;
        if (first?.preview && !first.preview.metadata_confirmed) await analyse(8192, first.preview.name);
      }
    } catch (e) { setErr(errMsg(e)); }
    try {
      const fd = await api.folders();
      setDest(fd.download_dir || "");
    } catch { /* the default folder is still sent by the server when left empty */ }
  };
  useEffect(() => { load(); }, [repoId]);

  const pick = (name: string) => {
    pickRef.current = name;
    void analyse(ctx || 8192, name);
  };

  const changeContext = (tokens: number) => { setCtx(tokens); void analyse(tokens, pickRef.current || undefined); };

  const downloadable = [
    ...(detail?.gguf_files || []).map((f: any) => ({ ...f, kind: "gguf", engine: "llama.cpp" })),
    ...(detail?.other_files || []).filter((f: any) => f.kind === "ninfer").map((f: any) => ({ ...f, engine: "ninfer" })),
  ];
  const mmproj = (detail?.other_files || []).find((f: any) => f.kind === "mmproj");
  const variants: any[] = pre?.variants || [];
  const recommended: string | null = pre?.recommended?.file ?? null;
  // While another file is being analysed, the previous file's numbers must not be shown
  // as if they were its own; for the same file (a new context) they stay until updated.
  const preview = pre?.preview && (pre.preview.name === pickRef.current || !checking) ? pre.preview : null;
  const current = preview ? variants.find((v: any) => v.name === preview.name) : null;
  // A split model is several files; every shard is needed for it to run.
  const shardNames: string[] = preview?.shards?.length ? preview.shards : (preview ? [preview.name] : []);
  // One row per version: a split model is one version made of several files.
  const position = (name: string) => downloadable.findIndex((f: any) => f.name === name);
  const analysed = [...variants].sort((a, b) => position(a.shards?.[0] || a.name) - position(b.shards?.[0] || b.name));
  const covered = new Set(analysed.flatMap((v) => v.shards?.length ? v.shards : [v.name]));
  const versionRows = [
    ...analysed.map((v) => ({ shown: v, size: v.size_bytes, label: v.is_split ? v.name.replace(/-\d{5}-of-\d{5}\.gguf$/i, "") : v.name })),
    ...downloadable.filter((f: any) => !covered.has(f.name) && !isAuxFile(f.name))
      .map((f: any) => ({ shown: null, size: f.size, label: f.name })),
  ];
  const shardFiles = shardNames.map((n) => downloadable.find((f: any) => f.name === n)).filter(Boolean);
  const totalBytes = shardFiles.reduce((s, f: any) => s + (f.size || 0), 0) || (current?.size_bytes ?? null);
  const offered = offeredContexts(preview?.context_options);
  const recommendedCtx = recommendedContexts(preview?.context_options);
  const ctxWarning = preview ? contextWarning(preview.context_options, ctx || preview.context_tokens) : null;
  const ctxOption = preview ? contextOption(preview.context_options, ctx || preview.context_tokens) : null;
  // A custom (non-preset) length stays selectable in the dropdown as its own entry.
  const selectChoices = ctx && !offered.includes(ctx) ? [...offered, ctx].sort((a, b) => a - b) : offered;
  const ctxMarker = (t: number) => recommendedCtx.includes(t) ? "" : " · slow here";
  const isRecommended = !!preview && preview.name === recommended;
  const hw = pre?.hardware || {};
  const gpu = hw.gpu_name ? `${hw.gpu_name} (${gib(hw.vram_total_mib)})` : "no supported graphics card detected";
  const speed = preview?.speed;
  const curve = (preview?.context_curve || []).filter((c: any) => c.decode || c.analytic_decode);

  const download = async () => {
    if (!preview || !shardFiles.length) return;
    setBusy(true); setErr(null); setNote(null);
    try {
      let reused = 0, started = 0;
      for (const f of shardFiles) {
        const r = await api.enqueueDownloadAt(repoId, f.name, dest.trim(), f.size, f.lfs_sha256, f.kind);
        if (r.reused) reused++;
        else started++;
      }
      const label = shardFiles.length > 1 ? `${shardFiles.length} files of ${preview.name}` : preview.name;
      setNote(started === 0
        ? `${label} is already in your library — nothing to download.`
        : `Downloading ${label} (${fmtBytes(totalBytes)}). It appears in My Models once its checksum is verified.` +
          (reused ? ` ${reused} file${reused > 1 ? "s" : ""} already in your library.` : ""));
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); }
  };

  // The preview carries its verdict as {verdict, reasons}; a list row carries a bare string.
  const pv: any = preview?.verdict;
  const verdictName: string | null | undefined = typeof pv === "string" ? pv : pv?.verdict;
  const verdictReasons: string[] | null | undefined = Array.isArray(pv?.reasons) ? pv.reasons : preview?.reasons;
  const verdict = verdictPill(verdictName);
  return (
    <div className="screen">
      <button className="linkbtn" onClick={goBack}>← Back to Find Models</button>
      <h1 className="mono" style={{ fontSize: 17, wordBreak: "break-all" }}>{repoId}</h1>
      {err && <Banner kind="error">{err}</Banner>}
      {note && <Banner kind="info">{note}</Banner>}
      {detail?.error && <Banner kind={detail.gated ? "warn" : "error"}>{detail.error}</Banner>}
      {checking && !preview && <Banner kind="info">Checking this model against your computer (reading its file details, not the model)…</Banner>}
      {pre?.error && <Banner kind="warn">This model could not be checked: {pre.error}. You can still download it.</Banner>}
      {pre?.warning && <Banner kind="info">{pre.warning}</Banner>}
      {(pre?.warnings || []).map((w: string, i: number) => <Banner key={i} kind="info">{w}</Banner>)}

      {detail && !detail.error && (
        <>
          {/* ---- what a person needs to decide, before downloading anything ---- */}
          <div className="card" aria-label="Model performance preview">
            <div className="opt-title">
              Model performance preview
              {preview && <span className={`pill ${verdict.cls}`}>{verdict.text}</span>}
              <span className="muted h-sub">{preview ? verdictHeadline(verdictName) : "preparing…"}</span>
            </div>
            {!preview && !checking && !pre?.error && <div className="muted small">No prediction is available for this repository yet.</div>}
            {preview && (
              <>
                <div className="small" style={{ marginBottom: 10 }}>{reasonsText(verdictReasons)}</div>
                <div className="cols">
                  <div>
                    <Row k={isRecommended ? "Recommended version" : "You selected"}>
                      <span className="mono small">{preview.name}</span>
                      {current?.quant ? <span className="pill muted" style={{ marginLeft: 8 }}>{current.quant}</span> : null}
                      {current?.bpw ? <span className="muted small" style={{ marginLeft: 8 }}>{qualityNote(current.bpw)}</span> : null}
                      {preview.is_split ? <span className="muted small" style={{ marginLeft: 8 }}>({shardNames.length} files)</span> : null}
                    </Row>
                    {!isRecommended && recommended && (
                      <div className="muted small" style={{ marginTop: 4 }}>
                        Recommended for this computer: <span className="mono">{recommended}</span> — {pre.recommended?.reason}.
                        <Btn small onClick={() => pick(recommended)}>Use recommended</Btn>
                      </div>
                    )}
                    <Row k="Engine">{pre.backend_id || "llama.cpp"}{pre.backend_build ? ` (build ${pre.backend_build})` : ""}</Row>
                    <Row k="How it would run">{executionLabel(preview.best?.mode)}</Row>
                    <Speed label="Response speed" band={speed?.decode} hint="tokens per second (a token is about ¾ of a word)" />
                    <Speed label="Prompt processing" band={speed?.prefill} hint="tokens per second for long prompts" />
                    {speed?.ttft_seconds?.low != null && speed.ttft_seconds?.high != null && (
                      <Row k="First reply after">
                        <span className="num">{fmtSeconds(speed.ttft_seconds.low)}–{fmtSeconds(speed.ttft_seconds.high)} s</span>
                        <span className="muted small" style={{ marginLeft: 6 }}>for a 4K-token prompt</span>
                      </Row>
                    )}
                    <Confidence speed={speed} />
                  </div>
                  <div>
                    <Row k="Context">
                      {selectChoices.length ? (
                        <>
                          <select value={ctx ?? ""} onChange={(e) => changeContext(Number(e.target.value))} aria-label="Context length" disabled={checking}>
                            {selectChoices.map((t) => (
                              <option key={t} value={t}>{contextLabel(t)} tokens{ctxMarker(t)}</option>
                            ))}
                          </select>
                          <input type="number" min={1024} step={1024} value={ctx ?? ""} aria-label="Custom context tokens"
                                 title="Any context length the engine accepts — slow lengths are allowed and warned about"
                                 onChange={(e) => { const v = Number(e.target.value); if (v >= 1024) changeContext(v); }}
                                 style={{ width: 96, marginLeft: 8 }} disabled={checking} />
                        </>
                      ) : <span className="muted">checking what fits…</span>}
                      <span className="muted small" style={{ marginLeft: 8 }}>
                        {preview.max_context_tokens && !ctxWarning
                          ? `up to ${contextLabel(preview.max_context_tokens)} is expected to run well`
                          : ctxWarning ? "" : ""}
                      </span>
                    </Row>
                    {ctxWarning && (
                      <Banner kind={ctxOption?.experimental ? "info" : "warn"}>
                        {ctxOption?.experimental ? "Experimental choice: " : "Slow choice: "}{ctxWarning}
                        {preview.recommended_context_tokens && preview.recommended_context_tokens !== preview.context_tokens
                          ? ` — about ${contextLabel(preview.recommended_context_tokens)} tokens is the largest that is expected to run without paging.`
                          : ""}
                        {" "}You can still download and run it: this is advice, not a limit.
                      </Banner>
                    )}
                    {preview.gpu_context_alternative && (
                      <div className="muted small">A context of {contextLabel(preview.gpu_context_alternative.context_tokens)} or less keeps the model on the graphics card, which is much faster.</div>
                    )}
                    <Row k="Graphics memory"><span className="num">{gib(preview.memory?.vram_mib)}</span><span className="muted small" style={{ marginLeft: 6 }}>of {gib(hw.vram_total_mib) || "unknown"}</span></Row>
                    <Row k="System memory"><span className="num">{gib(preview.memory?.ram_mib)}</span><span className="muted small" style={{ marginLeft: 6 }}>of {gib(hw.ram_total_mib) || "unknown"}</span></Row>
                    <Row k="Download size"><span className="num">{fmtBytes(preview.download_bytes)}</span></Row>
                    <Row k="Disk space needed"><span className="num">{fmtBytes(totalBytes)}</span><span className="muted small" style={{ marginLeft: 6 }}>nothing else is stored</span></Row>
                    <div className="muted small" style={{ marginTop: 6 }}>Checked for: {gpu}, {gib(hw.ram_total_mib)} RAM.</div>
                  </div>
                </div>

                {curve.length > 1 && (
                  <div style={{ marginTop: 10 }}>
                    <div className="small" style={{ fontWeight: 600 }}>Speed as the conversation gets longer</div>
                    <div className="muted small">The memory for the whole context is reserved up front; speed follows how much of it is actually filled.</div>
                    <table className="tbl" style={{ marginTop: 4 }}>
                      <thead><tr><th>Conversation length</th><th>Response speed (estimate)</th></tr></thead>
                      <tbody>
                        {curve.map((c: any) => (
                          <tr key={c.occupancy_tokens}>
                            <td>{contextLabel(c.occupancy_tokens)} tokens{c.occupancy_tokens === preview.context_tokens ? " (the full context)" : ""}</td>
                            <td>{bandText(c.decode || c.analytic_decode) || "—"} tokens/s</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                <div style={{ marginTop: 12, display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <DestinationPicker dest={dest} setDest={setDest} sizeBytes={totalBytes} />
                </div>
                <div style={{ marginTop: 8, display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <Btn kind="primary" onClick={download} disabled={busy || !shardFiles.length}
                       title={verdictName === "NOT SUPPORTED" ? "You can still download it; it is not expected to run on this computer" : undefined}>
                    {busy ? "Starting…" : `${isRecommended ? "Download recommended version" : "Download this version"} (${fmtBytes(totalBytes)})`}
                  </Btn>
                  <Btn onClick={() => document.getElementById("versions")?.scrollIntoView({ behavior: "smooth", block: "start" })}>Choose another version</Btn>
                  {verdictName === "NOT SUPPORTED" && (
                    <span className="warn-text small">
                      It needs about {gib(preview.verdict?.fit_evidence?.weights_and_minimum_context_mib)} of memory and this computer can give about {gib(preview.verdict?.fit_evidence?.ram_budget_mib)} of system memory plus {gib(preview.verdict?.fit_evidence?.graphics_memory_total_mib)} of graphics memory. You are free to download it anyway.
                    </span>
                  )}
                  {verdictName === "PAGING EXPECTED" && <span className="warn-text small">Slower but valid: it runs by paging part of its memory. A faster placement is not available on this computer.</span>}
                </div>
                <div className="muted small" style={{ marginTop: 6 }}>
                  This is a <strong>prediction</strong>, not a measurement: nothing has been downloaded or run. After downloading, open My Models and click Auto Optimize —
                  it measures what actually runs best here, and that verified result replaces this estimate. Every file is checked against its published SHA-256 first.
                </div>
              </>
            )}
          </div>

          {/* ---- every version of the model; the choice stays with the user ---- */}
          <div className="card" id="versions">
            <h2>Choose a version <span className="muted h-sub">smaller files are more compressed (lower quality); larger ones need more memory</span></h2>
            <table className="tbl">
              <thead><tr><th>File</th><th>Quality</th><th>Size</th><th>On this computer</th><th>Speed (estimate)</th><th></th></tr></thead>
              <tbody>
                {versionRows.map(({ shown, size, label }) => {
                  const p = verdictPill(shown?.verdict);
                  return (
                    <tr key={label} className={preview?.name === shown?.name ? "tr-active" : ""}
                        onClick={(e) => { if (shown && !(e.target as HTMLElement).closest("button")) pick(shown.name); }}
                        style={{ cursor: shown ? "pointer" : "default" }}>
                      <td className="mono small">{label}{shown?.is_split ? <span className="muted"> ({shown.shards.length} files)</span> : null}</td>
                      <td className="small">{shown?.bpw ? qualityNote(shown.bpw) : "—"}{shown?.quant ? <span className="pill muted" style={{ marginLeft: 6 }}>{shown.quant}</span> : null}</td>
                      <td>{size ? fmtBytes(size) : "—"}</td>
                      <td style={{ minWidth: 150 }}>
                        {shown ? <span className={`pill ${p.cls}`} title={shown.reasons?.join(" ")}>{p.text}</span> : <span className="muted small">{checking ? "checking…" : "not checked"}</span>}
                        {shown?.vram_mib != null && <div className="muted small">{gib(shown.vram_mib)} graphics memory · {gib(shown.ram_mib)} RAM</div>}
                      </td>
                      <td className="small">{bandText(shown?.decode_tps) ? `${bandText(shown.decode_tps)} tokens/s` : "—"}</td>
                      <td>{shown ? <Btn small onClick={() => pick(shown.name)}>{preview?.name === shown.name ? "Selected" : shown.name === recommended ? "Recommended" : "Select"}</Btn> : null}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {variants.some((v: any) => v.metadata_basis && v.metadata_basis !== "header") && (
              <div className="muted small" style={{ marginTop: 6 }}>Versions not yet read directly are described from this model's other version and their own published file size; selecting one reads its own details.</div>
            )}
          </div>

          {/* ---- what else the repository holds; kept apart from this model's versions ---- */}
          {((pre?.other_models?.length || 0) > 0 || (pre?.auxiliary_files?.length || 0) > 0) && (
            <details className="card">
              <summary>Other files in this repository <span className="muted h-sub">not versions of this model</span></summary>
              {(pre.other_models || []).map((m: any) => (
                <Row key={m.family} k={`Another model: ${m.family}`}>
                  <span className="small">{m.files.join(", ")}</span>
                  <span className="muted small" style={{ marginLeft: 6 }}>not analysed here</span>
                </Row>
              ))}
              {(pre.auxiliary_files || []).length > 0 && (
                <Row k="Not models">
                  <span className="small">{pre.auxiliary_files.map((a: any) => a.name).join(", ")}</span>
                  <span className="muted small" style={{ marginLeft: 6 }}>vision projectors and calibration data: used beside a model, never run on their own</span>
                </Row>
              )}
            </details>
          )}

          {/* ---- optional detail for people who want it ---- */}
          {preview && (
            <details className="card">
              <summary>Technical details</summary>
              <Row k="Architecture">{preview.facts?.arch} · {preview.facts?.model_type}{preview.facts?.looped ? ` (${preview.facts.n_layers_physical} blocks, ${preview.facts.n_execution_slots} execution steps)` : ` (${preview.facts?.n_layers_physical} layers)`}</Row>
              <Row k="Parameters">{preview.facts?.n_params_total ? `${(preview.facts.n_params_total / 1e9).toFixed(1)}B total` : "unknown"}{preview.facts?.is_moe ? ` · ${(preview.facts.n_params_active / 1e9).toFixed(1)}B used per token (${preview.facts.n_experts_active} of ${preview.facts.n_experts} experts)` : ""}</Row>
              <Row k="Attention">{preview.facts?.attention || "unknown"} · {preview.facts?.head_count ?? "?"} heads, {Array.isArray(preview.facts?.head_count_kv) ? "mixed" : preview.facts?.head_count_kv ?? "?"} KV heads · trained for {preview.facts?.context_length_train ? contextLabel(preview.facts.context_length_train) : "unknown"} context</Row>
              <Row k="Memory breakdown">weights {gib((preview.memory?.weight_placement?.non_expert_gpu_mib || 0) + (preview.memory?.weight_placement?.expert_gpu_mib || 0))} on the GPU, {gib((preview.memory?.weight_placement?.non_expert_host_mib || 0) + (preview.memory?.weight_placement?.expert_host_mib || 0))} in RAM · context cache {gib(preview.memory?.kv_mib)} · compute buffers {gib(preview.memory?.compute_buffers_mib)}</Row>
              <Row k="Predicted settings">{settingsText(preview.best?.config) || "engine defaults"}</Row>
              {preview.scheduler_workaround && (
                <Row k="Memory workaround in use">
                  <span className="small">{preview.scheduler_workaround.note}</span>
                </Row>
              )}
              {preview.memory_evidence && (
                <Row k="Allocation estimate evidence">
                  <span className={`prov ${preview.memory_evidence.class === "MEASURED_LOCAL" ? "prov-measured"
                    : preview.memory_evidence.class === "HEURISTIC" ? "prov-unavail" : "prov-est"}`}>
                    {preview.memory_evidence.class}
                  </span>
                  <span className="muted small" style={{ marginLeft: 6 }}>{preview.memory_evidence.detail}</span>
                </Row>
              )}
              {preview.facts?.is_moe && (
                <Row k="Expert routing">
                  {preview.moe?.routed_layers ?? "?"} of {preview.facts.n_layers_physical} layers carry experts
                  {preview.moe?.n_shared_experts ? ` · ${preview.moe.n_shared_experts} shared expert(s) per layer` : ""}
                  {preview.moe?.looped ? " · looped architecture (blocks are revisited)" : ""}
                  {preview.moe?.predicted_strategy ? ` · predicted strategy: ${preview.moe.predicted_strategy}` : ""}
                  {preview.moe?.predicted_expert_cache_mib ? ` · ${preview.moe.predicted_expert_cache_mib} MiB expert cache` : ""}
                </Row>
              )}
              <Row k="Based on">{preview.metadata_basis_label || "this file's own header"} · engine build {pre.backend_build || "unknown"}</Row>
              {speed?.references?.length > 0 && <Row k="Speed scaled from">{speed.references.map((r: any) => `${r.label} (${r.decode_tps?.toFixed?.(0)} tokens/s, measured here)`).join("; ")}</Row>}
              {preview.candidates?.length > 1 && (
                <>
                  <div className="small" style={{ fontWeight: 600, marginTop: 8 }}>Other placements considered</div>
                  <table className="tbl">
                    <thead><tr><th>Placement</th><th>Graphics memory</th><th>System memory</th><th>Speed (estimate)</th></tr></thead>
                    <tbody>
                      {preview.candidates.map((c: any, i: number) => (
                        <tr key={i}><td>{c.label}</td><td>{gib(c.vram_mib)}</td><td>{gib(c.ram_mib)}</td><td>{bandText(c.decode_tps) || "—"} tokens/s</td></tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </details>
          )}

          {mmproj && (
            <Banner kind="info">
              This repository also ships a vision projector ({mmproj.name}). Image input has not been verified on this computer, so NIS runs the model as text-only.
            </Banner>
          )}
        </>
      )}
      <DownloadsPanel onChanged={() => { if (note && !note.startsWith("Downloading")) setNote("Download finished — open My Models and click Auto Optimize to measure it."); }} />
      {note?.startsWith("Downloading") && <Btn onClick={() => onNavigate("mymodels")}>Open My Models</Btn>}
    </div>
  );
}
