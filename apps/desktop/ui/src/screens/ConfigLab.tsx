import React, { useEffect, useMemo, useRef, useState } from "react";
import { api, betterWorse, describeConfig, errMsg, fmtNum, fmtSeconds, fmtTokens, runnable, statusPill, usePoll } from "../api";
import { Banner, Btn, Prediction, Prov, Row, StatusPill } from "../components";

const CTX_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
const DEFAULT_KV_TYPES = ["auto", "f16", "q8_0", "q4_0"];
const NINFER_KV_TYPES = ["auto", "f16", "bf16", "q8_0", "fp8"];
type Num = number | null;
const num = (v: string): Num => (v === "" ? null : Number(v));

const LIMIT_TEXT: Record<string, string> = {
  dedicated_vram: "Needs more GPU memory than this card has. Move work off the GPU (fewer GPU layers, experts in system RAM) or use a smaller context.",
  free_vram: "Another program is using GPU memory right now. Close it, or reduce these settings.",
  host_ram: "Not enough system RAM is free for the parts kept in RAM. The model will still load, but it will probably be slow until memory is freed.",
  unknown_metadata: "The model file does not describe enough to predict this. Try it to find out.",
  automatic_fit_decides: "With automatic placement the engine decides at load time what fits where, so the total cannot be predicted beforehand.",
};

const GAP_LABELS: Record<string, string> = {
  device_weights: "Model weights on the GPU", host_weights: "Model weights in system RAM",
  kv_cache: "Context cache", compute_buffers: "Working memory",
};

export function ConfigLab({ selectedModel, runtime, restoreRequest, onRestored, onNavigate }: any) {
  const models = runnable(usePoll<any[]>(() => api.localModels(), 8000));
  const backends = usePoll<any[]>(() => api.backends(), 15000) || [];
  const [artifactId, setArtifactId] = useState(selectedModel || "");
  const [backendId, setBackendId] = useState("llama.cpp");
  // pending (what-if) settings — nothing is applied until "Apply"
  const [ctx, setCtx] = useState(8192);
  const [promptTokens, setPromptTokens] = useState(1024);
  const [outputTokens, setOutputTokens] = useState(512);
  const [kvK, setKvK] = useState("auto");
  const [kvV, setKvV] = useState("auto");
  const [gpuLayers, setGpuLayers] = useState<Num>(999);
  const [moeCache, setMoeCache] = useState(0);
  const [cpuMoe, setCpuMoe] = useState(false);
  const [cpuShare, setCpuShare] = useState(0);
  const [fa, setFa] = useState("auto");
  const [threads, setThreads] = useState<Num>(null);
  const [batch, setBatch] = useState<Num>(null);
  const [ubatch, setUbatch] = useState<Num>(null);
  const [parallel, setParallel] = useState(1);
  const [nCpuMoe, setNCpuMoe] = useState<Num>(null);
  const [loadMode, setLoadMode] = useState<string>("auto");
  const [expertHostMib, setExpertHostMib] = useState<Num>(null);
  const [hostKvMib, setHostKvMib] = useState<Num>(null);
  const [expertDmaShare, setExpertDmaShare] = useState<Num>(null);
  const [est, setEst] = useState<any>(null);
  const [estErr, setEstErr] = useState<string | null>(null);
  const [applying, setApplying] = useState(false);
  const [note, setNote] = useState<{ kind: "info" | "warn" | "error"; text: string } | null>(null);
  const [benchId, setBenchId] = useState<string | null>(null);
  const [benchDone, setBenchDone] = useState<any>(null);
  const debounce = useRef<any>(null);
  const seq = useRef(0);

  useEffect(() => { if (selectedModel) setArtifactId(selectedModel); }, [selectedModel]);
  useEffect(() => {
    if (!models.length) return;
    if (models.find((m: any) => m.id === artifactId && m.present)) return;
    const first = models.find((m: any) => m.present);
    if (first) setArtifactId(first.id);
  }, [models, artifactId]);
  const model = models.find((m: any) => m.id === artifactId);
  const profile = model?.profile || null;
  const isNinfer = backendId === "ninfer";
  const isMoE = !!model?.is_moe;
  useEffect(() => { if (model?.artifact_kind === "ninfer") setBackendId("ninfer"); }, [model?.artifact_kind]);

  const backend = backends.find((b: any) => b.backend_id === backendId);
  const kvTypes: string[] = isNinfer ? NINFER_KV_TYPES : (backend?.kv_types?.length ? backend.kv_types : DEFAULT_KV_TYPES);
  const usableBackends = backends.filter((b: any) => b.present && b.managed);

  const settings = useMemo(() => ({
    kv_k: kvK, kv_v: isNinfer ? "auto" : kvV, cpu_moe: cpuMoe, expert_cache_mib: moeCache,
    moe_cache_cpu_share: isNinfer ? 0 : cpuShare, gpu_layers: gpuLayers, flash_attn: isNinfer ? "auto" : fa,
    threads, batch, ubatch, parallel_slots: parallel, n_cpu_moe: isNinfer ? null : nCpuMoe,
    load_mode: isNinfer ? null : loadMode, expert_host_mib: isNinfer ? expertHostMib : null,
    host_kv_mib: isNinfer ? hostKvMib : null, expert_dma_share: isNinfer ? expertDmaShare : null,
  }), [kvK, kvV, cpuMoe, moeCache, cpuShare, gpuLayers, fa, threads, batch, ubatch, parallel, nCpuMoe, loadMode,
       expertHostMib, hostKvMib, expertDmaShare, isNinfer]);

  // Recompute the what-if prediction whenever a setting changes. Stale replies are dropped.
  useEffect(() => {
    if (!artifactId) return;
    clearTimeout(debounce.current);
    const mine = ++seq.current;
    debounce.current = setTimeout(async () => {
      try {
        const r = await api.estimate({ artifact_id: artifactId, backend_id: backendId, context_capacity_tokens: ctx,
                                        planned_prompt_tokens: promptTokens, planned_output_tokens: outputTokens, settings });
        if (mine === seq.current) { setEst(r); setEstErr(null); }
      } catch (e) { if (mine === seq.current) setEstErr(errMsg(e)); }
    }, 80);
    return () => clearTimeout(debounce.current);
  }, [artifactId, backendId, ctx, promptTokens, outputTokens, settings]);

  // "Restore Best Settings": put a saved profile into the pending settings (nothing is started).
  const restored = useRef<{ id: string; artifact: string } | null>(null);
  const loadProfile = (p: any, announce: string) => {
    restored.current = { id: p.id, artifact: p.artifact_id };
    edited.current = false;
    const cfg = JSON.parse(p.config_json || "{}");
    setCtx(p.tested_ctx || cfg.context_tokens || 4096);
    setCpuMoe(!!cfg.cpu_moe);
    setMoeCache(cfg.moe_cache_mib || 0);
    setCpuShare(cfg.moe_cache_cpu_share || 0);
    setGpuLayers(cfg.gpu_layers === undefined ? 999 : cfg.gpu_layers);
    setThreads(cfg.threads ?? null);
    setBatch(cfg.batch ?? null);
    setUbatch(cfg.ubatch ?? null);
    setParallel(cfg.parallel_slots ?? 1);
    setNCpuMoe(cfg.n_cpu_moe ?? null);
    setLoadMode(cfg.load_mode ?? "auto");
    setExpertHostMib(cfg.expert_host_mib ?? null);
    setHostKvMib(cfg.host_kv_mib ?? null);
    setExpertDmaShare(cfg.expert_dma_share ?? null);
    setKvK(cfg.kv_k || "auto");
    setKvV(cfg.kv_v ?? "auto");
    setFa(cfg.flash_attn ?? "auto");
    setBackendId(p.backend_id || "llama.cpp");
    setNote({ kind: "info", text: `${announce} (${describeConfig(cfg, p.backend_id)}). Measured decode ${fmtNum(p.decode_tps, 1)} tok/s on ${fmtTokens(p.tested_ctx)} context. Nothing is running yet — choose Apply.` });
  };
  useEffect(() => {
    if (!restoreRequest || !models.length) return;
    let active = true;
    api.profiles().then((profiles: any[]) => {
      if (!active) return;
      const saved = profiles.find(p => p.id === restoreRequest.profileId);
      if (!saved || !models.some(m => m.id === saved.artifact_id && m.present))
        throw new Error("The saved profile or model is unavailable.");
      startedFrom.current = saved.artifact_id;
      setArtifactId(saved.artifact_id);
      loadProfile(saved, "Restored the saved best settings");
    }).catch(e => { if (active) setNote({ kind: "error", text: errMsg(e) }); })
      .finally(() => { if (active) onRestored?.(); });
    return () => { active = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [restoreRequest?.tick, models.length]);

  // Open on the saved best settings when the model has them: the what-if preview then starts
  // from numbers that were actually measured. Generic defaults sit outside what was tested,
  // so every speed would read "cannot be predicted". Choosing a model is not an edit; changing
  // any setting is, and from then on the settings stay as the user left them.
  const edited = useRef(false);
  const startedFrom = useRef<string | null>(null);
  useEffect(() => {
    if (!model || !profile || edited.current || startedFrom.current === model.id) return;
    startedFrom.current = model.id;
    loadProfile(profile, "Showing your saved best settings");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model?.id, profile?.id]);

  const pendingConfig = () => ({
    gpu_layers: gpuLayers, context_tokens: ctx,
    ...(isNinfer ? {} : { flash_attn: fa }), kv_k: kvK, ...(isNinfer ? {} : { kv_v: kvV }),
    cpu_moe: cpuMoe, moe_cache_mib: moeCache,
    ...(isNinfer ? {} : { moe_cache_cpu_share: cpuShare }),
    ...(threads != null ? { threads } : {}), ...(batch != null ? { batch } : {}),
    ...(isNinfer ? {} : { n_cpu_moe: nCpuMoe }), ...(isNinfer || loadMode !== "auto" ? (isNinfer ? {} : { load_mode: loadMode }) : {}),
  });

  const applied = runtime?.applied_config;
  const runningThisModel = runtime?.state === "ready" && runtime?.artifact_id === artifactId && runtime?.backend_id === backendId;
  const same = (a: any, b: any) => String(a) === String(b);
  const glText = (v: any) => (v === null || v === undefined ? "automatic" : v >= 999 ? "all" : v);
  const compare = [
    { k: "Context", a: ctx, b: applied?.context_tokens },
    { k: "GPU layers", a: glText(gpuLayers), b: glText(applied?.gpu_layers) },
    { k: "Experts in RAM", a: cpuMoe, b: !!applied?.cpu_moe },
    { k: "Expert cache", a: moeCache, b: applied?.moe_cache_mib ?? 0 },
    ...(!isNinfer ? [
      { k: "Flash attention", a: fa, b: applied?.flash_attn ?? "auto" },
      { k: "Context cache", a: kvK === kvV ? kvK : `${kvK}/${kvV}`, b: applied?.kv_k ?? "auto" },
    ] : []),
    { k: "Threads", a: threads ?? "automatic", b: applied?.threads ?? "automatic" },
  ];
  const differs = !runningThisModel || compare.some((c) => !same(c.a, c.b));

  const apply = async () => {
    setApplying(true); setNote(null);
    try {
      if (!edited.current && restored.current && restored.current.artifact === artifactId) {
        const result = await api.applyProfile(restored.current.id);
        if (!result.ok) throw new Error(result.problems?.join(", ") || "Profile launch failed");
      } else await api.runtimeStart({
        artifact_id: artifactId, backend_id: backendId, ...pendingConfig(),
        extra: {
          ...(ubatch != null ? { ubatch } : {}), ...(parallel > 1 ? { parallel_slots: parallel } : {}),
          ...(isNinfer ? { expert_dma_share: expertDmaShare, expert_host_mib: expertHostMib, host_kv_mib: hostKvMib } : {}),
        },
      });
      setNote({ kind: "info", text: `Applied. ${model?.file_name || "The model"} is running on ${backendId} — open Run / Chat to use it.` });
    } catch (e) { setNote({ kind: "error", text: errMsg(e) }); } finally { setApplying(false); }
  };

  const benchPolled = usePoll<any>(() => api.benchmarkStatus(benchId!), 2000, !!benchId && !["done", "error", "canceled"].includes(benchDone?.status));
  useEffect(() => {
    if (benchPolled && ["done", "error", "canceled"].includes(benchPolled.status)) {
      setBenchDone(benchPolled);
      const rows = (benchPolled.results || []).filter((r: any) => !r.error);
      setNote(benchPolled.status === "done"
        ? (rows.length ? { kind: "info", text: "Measured: " + rows.map((r: any) => `${r.prompt_tokens}-token prompt → decode ${fmtNum(r.decode_tps, 1)} tok/s, prefill ${fmtNum(r.prefill_tps, 0)} tok/s`).join(" · ") + ". The model was unloaded afterwards; choose Apply to run it." }
                        : { kind: "warn", text: `The benchmark did not produce a valid measurement: ${JSON.stringify(benchPolled.results?.[0]?.error || "?").slice(0, 200)}` })
        : { kind: "warn", text: `Benchmark ${benchPolled.status}: ${benchPolled.error || ""}` });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [benchPolled?.status]);

  const runCalibration = async () => {
    setBenchDone(null); setNote(null);
    try {
      const r = await api.startBenchmark({
        artifact_id: artifactId, backend_id: backendId, context_tokens: ctx, repeats: 2,
        config: pendingConfig(),
        workloads: [{ prompt_tokens: Math.min(promptTokens, Math.floor(ctx / 2)), output_tokens: Math.min(outputTokens, 256) }],
      });
      setBenchId(r.job_id ?? r.benchmark_id);
      setNote({ kind: "info", text: "Measuring these exact settings. The model is loaded, tested for correct answers and timed, then unloaded." });
    } catch (e) { setNote({ kind: "error", text: errMsg(e) }); }
  };

  const benching = !!benchId && !["done", "error", "canceled"].includes(benchDone?.status);

  const preds = est?.predictions || {};
  const ranges = est?.ranges || {};
  const plan = est?.memory_plan;
  const vs = est?.vs_recommended;
  const provOf = (k: string) => ranges?.[k]?.provenance || null;
  const suffix = (delta: number | null | undefined) => {
    const w = betterWorse(delta, true);
    return w ? ` (${w}${w === "about the same" ? " as" : " than"} optimized)` : "";
  };
  const limiting = plan?.limiting_factor;
  const mp = runtime?.measured_placement;
  const plannerGap = runtime?.planner_gap;
  // Measured for these settings, but not at this prompt length: say that, not "never measured".
  const domain: [number, number] | undefined = ranges?.decode_tps?.domain;
  const outOfDomain = !!(domain && Object.values(ranges).some((r: any) => String(r?.provenance || "").includes("out-of-domain")));
  const domainText = domain ? (domain[0] === domain[1] ? `a ${fmtNum(domain[0], 0)}-token prompt` : `${fmtNum(domain[0], 0)}–${fmtNum(domain[1], 0)}-token prompts`) : "";
  const askedTokens = Math.min(promptTokens, Math.max(ctx - 512, 128));

  return (
    <div className="screen">
      <h1>Advanced Settings <span className="muted h-sub">change settings and see the predicted effect before anything is applied</span></h1>
      {note && <Banner kind={note.kind}>{note.text}</Banner>}
      {estErr && <Banner kind="error">{estErr}</Banner>}
      {!models.some((m: any) => m.present) && <Banner kind="warn">No models yet — <Btn onClick={() => onNavigate("discover")}>find one to download</Btn>.</Banner>}
      {runtime?.blocked_by && <Banner kind="info">Settings can be changed, but the model cannot be started while {runtime.blocked_by}.</Banner>}

      <div className="cols">
        <div className="card" onChangeCapture={(e: any) => { if (e.target?.getAttribute?.("aria-label") !== "Model") edited.current = true; }}>
          <h2>Settings <span className="muted h-sub">preview only — nothing changes until you choose Apply</span></h2>
          <Row k="Model">
            <select value={artifactId} onChange={(e) => setArtifactId(e.target.value)} aria-label="Model">
              {models.map((m: any) => <option key={m.id} value={m.id} disabled={!m.present}>{m.file_name}{m.present ? "" : " (file missing)"}</option>)}
            </select>
          </Row>
          <Row k="Engine">
            <select value={backendId} onChange={(e) => setBackendId(e.target.value)} aria-label="Engine">
              {backends.filter((b: any) => b.present).map((b: any) => (
                <option key={b.backend_id} value={b.backend_id} disabled={b.status !== "READY"}>{b.backend_id}{b.status !== "READY" ? ` (${statusPill(b.status).text})` : ""}</option>
              ))}
            </select>
          </Row>
          <Row k="Context capacity">
            <select value={CTX_CHOICES.includes(ctx) ? ctx : ""} aria-label="Context capacity"
                    onChange={(e) => e.target.value && setCtx(+e.target.value)}>
              {CTX_CHOICES.map((c) => <option key={c} value={c}>{fmtTokens(c)} tokens</option>)}
              {!CTX_CHOICES.includes(ctx) && <option value="">{fmtTokens(ctx)} (custom)</option>}
            </select>
            {/* Phase 15 B3: an editable field — any length the engine accepts, presets are not a limit. */}
            <input type="number" min={1024} step={1024} value={ctx} aria-label="Custom context tokens"
                   title="Any context length; slow lengths are allowed and warned about, never blocked"
                   onChange={(e) => { const v = Number(e.target.value); if (v >= 1024) setCtx(Math.min(v, 1048576)); }}
                   style={{ width: 96, marginLeft: 8 }} />
          </Row>
          <Row k="Prompt length to test">
            <input type="range" min={128} max={Math.max(ctx - 512, 128)} step={128} value={Math.min(promptTokens, Math.max(ctx - 512, 128))} aria-label="Prompt tokens"
                   onChange={(e) => setPromptTokens(+e.target.value)} />
            <b>&nbsp;{fmtNum(Math.min(promptTokens, Math.max(ctx - 512, 128)), 0)} tokens</b>
            <span className="muted small">&nbsp;capacity is the maximum; this is how full the conversation is</span>
          </Row>
          <Row k="Reply length">
            <input type="range" min={64} max={4096} step={64} value={outputTokens} aria-label="Reply tokens" onChange={(e) => setOutputTokens(+e.target.value)} />
            <b>&nbsp;{fmtNum(outputTokens, 0)} tokens</b>
          </Row>

          {!isNinfer && (
            <>
              <Row k="GPU layers">
                <input type="range" min={-1} max={999} step={1} value={gpuLayers === null ? -1 : gpuLayers >= 999 ? 999 : gpuLayers} aria-label="GPU layers"
                       onChange={(e) => setGpuLayers(+e.target.value < 0 ? null : +e.target.value)} />
                <b>&nbsp;{gpuLayers === null ? "automatic" : gpuLayers >= 999 ? "all" : gpuLayers}</b>
                <span className="muted small">&nbsp;fewer layers fit smaller cards but run slower</span>
              </Row>
              <Row k="Flash attention"><select value={fa} onChange={(e) => setFa(e.target.value)} aria-label="Flash attention">{["auto", "on", "off"].map((v) => <option key={v}>{v}</option>)}</select></Row>
              <Row k="Context cache precision">
                <select value={kvK} onChange={(e) => setKvK(e.target.value)} aria-label="K cache type">{kvTypes.map((v) => <option key={v} value={v}>{v}</option>)}</select>
                <select value={kvV} onChange={(e) => setKvV(e.target.value)} aria-label="V cache type">{kvTypes.map((v) => <option key={v} value={v}>{v}</option>)}</select>
                <span className="muted small">compressed (q8_0, q4_0) saves memory; it is not always faster</span>
              </Row>
              {isMoE && (
                <>
                  <Row k="Experts in system RAM">
                    <input type="checkbox" checked={cpuMoe} onChange={(e) => setCpuMoe(e.target.checked)} />
                    <span className="muted small">&nbsp;keeps most of the model in RAM so it fits a small card</span>
                  </Row>
                  <Row k="GPU expert cache (MiB)">
                    <input type="range" min={0} max={8192} step={64} value={moeCache} aria-label="Expert cache MiB"
                           onChange={(e) => setMoeCache(+e.target.value)} disabled={!cpuMoe && nCpuMoe == null} />
                    <b>&nbsp;{fmtNum(moeCache, 0)} MiB</b>
                    <span className="muted small">&nbsp;the most-used experts are kept on the GPU; needs experts in RAM</span>
                  </Row>
                  <Row k="CPU share of uncached experts">
                    <input type="range" min={0} max={1} step={0.05} value={cpuShare} aria-label="CPU share" onChange={(e) => setCpuShare(+e.target.value)} disabled={!moeCache} />
                    <b>&nbsp;{(cpuShare * 100).toFixed(0)}%</b>
                  </Row>
                  <Row k="Layers with experts in RAM">
                    <input type="number" min={0} max={999} value={nCpuMoe ?? ""} placeholder="all or none" aria-label="First N layers with experts in RAM"
                           onChange={(e) => setNCpuMoe(num(e.target.value))} />
                    <span className="muted small">an alternative to "all experts in RAM": only the first N layers</span>
                  </Row>
                  <Row k="Hold model in RAM">
                    <select value={loadMode} onChange={(e) => setLoadMode(e.target.value)} aria-label="Hold model in RAM">{["auto", "none", "mlock", "dio"].map((v) => <option key={v} value={v}>{v === "auto" ? "engine default" : v}</option>)}</select>
                    <span className="muted small">pinning avoids re-reading experts from disk; it uses more committed memory</span>
                  </Row>
                </>
              )}
            </>
          )}
          {isNinfer && isMoE && (
            <>
              <Row k="Experts in system RAM">
                <input type="checkbox" checked={cpuMoe} onChange={(e) => setCpuMoe(e.target.checked)} aria-label="Experts in system RAM" />
                <span className="muted small">&nbsp;without this the whole model must fit in GPU memory</span>
              </Row>
              <Row k="Experts held in RAM (MiB)">
                <input type="number" min={0} step={256} value={expertHostMib ?? ""} placeholder="engine decides" aria-label="Host expert budget MiB" onChange={(e) => setExpertHostMib(num(e.target.value))} />
                <span className="muted small">an explicit budget leaves room for the context cache; the engine's default takes all it can</span>
              </Row>
              <Row k="Context cache in RAM (MiB)">
                <input type="number" min={0} step={256} value={hostKvMib ?? ""} placeholder="engine default 8192" aria-label="Host KV budget MiB" onChange={(e) => setHostKvMib(num(e.target.value))} />
                <span className="muted small">the default of 8192 MiB is held firmly in RAM and can fail to allocate</span>
              </Row>
              <Row k="GPU expert cache (MiB)">
                <input type="range" min={0} max={8192} step={64} value={moeCache} aria-label="Expert cache MiB" onChange={(e) => setMoeCache(+e.target.value)} disabled={!cpuMoe} />
                <b>&nbsp;{fmtNum(moeCache, 0)} MiB</b>
              </Row>
              <Row k="GPU share of uncached experts">
                <input type="range" min={0} max={1} step={0.05} value={expertDmaShare ?? 0.5} aria-label="GPU share"
                       onChange={(e) => setExpertDmaShare(+e.target.value)} disabled={!moeCache} />
                <b>&nbsp;{((expertDmaShare ?? 0.5) * 100).toFixed(0)}%</b>
                <span className="muted small">&nbsp;the CPU handles the rest</span>
              </Row>
            </>
          )}
          {isNinfer && <Row k="Context cache precision"><select value={kvK} onChange={(e) => setKvK(e.target.value)} aria-label="K cache type">{kvTypes.map((v) => <option key={v} value={v}>{v}</option>)}</select></Row>}

          <Row k="CPU threads"><input type="number" min={1} max={256} value={threads ?? ""} placeholder="engine default" aria-label="CPU threads" onChange={(e) => setThreads(num(e.target.value))} /></Row>
          <Row k="Batch size"><input type="number" min={1} max={8192} step={16} value={batch ?? ""} placeholder="engine default" aria-label="Batch size" onChange={(e) => setBatch(num(e.target.value))} /></Row>
          <Row k="Micro-batch"><input type="number" min={1} max={8192} step={16} value={ubatch ?? ""} placeholder="engine default" aria-label="Micro-batch" onChange={(e) => setUbatch(num(e.target.value))} /></Row>
          <Row k="Parallel requests"><input type="number" min={1} max={16} value={parallel} aria-label="Parallel requests" onChange={(e) => setParallel(Math.max(1, +e.target.value || 1))} /></Row>

          <div className="toolbar" style={{ marginTop: 12 }}>
            <Btn kind="primary" onClick={apply} disabled={applying || !artifactId || !!runtime?.blocked_by}>
              {applying ? "Loading…" : differs ? "Apply" : "Running with these settings"}
            </Btn>
            <Btn onClick={runCalibration} disabled={!artifactId || benching || !!runtime?.blocked_by}>Measure these settings</Btn>
            {benching && <Btn kind="danger" onClick={() => benchId && api.cancelBenchmark(benchId).catch((e) => setNote({ kind: "error", text: errMsg(e) }))}>Stop measuring</Btn>}
            {profile && <Btn onClick={() => loadProfile(profile, "Restored the saved best settings")} title="Put the saved fastest verified settings into this preview">Restore Best Settings</Btn>}
          </div>
          {differs && runtime?.state === "ready" && <div className="muted small" style={{ marginTop: 6 }}>Applying restarts the model, so the current conversation is cleared.</div>}
        </div>

        <div>
          <div className="card">
            <h2>Predicted effect <span className="muted h-sub">updates as settings change; every number says where it comes from</span></h2>
            {est?.provenance === "uncalibrated" && (outOfDomain ? (
              <Banner kind="info">These settings were measured with {domainText}. NIS does not guess speed for a {fmtNum(askedTokens, 0)}-token prompt — move “Prompt length to test” into the measured range, or measure this length.</Banner>
            ) : (
              <Banner kind="info">No measurement exists yet for exactly these settings, so speed cannot be predicted. Run <Btn onClick={() => onNavigate("optimize", artifactId)}>Auto Optimize</Btn> or Measure these settings — then predictions appear here.</Banner>
            ))}
            {/* Phase 15 B4 — warnings, never blocks: a slow or paging context can still be applied. */}
            {(est?.context_advice?.warnings || []).map((w: string, i: number) => (
              <Banner key={i} kind="warn">{w} These settings are not blocked — the choice stays yours.</Banner>
            ))}
            {est?.context_advice?.context_tokens != null && (
              <div className="muted small" style={{ marginBottom: 8 }}>
                Capacity and fill are different things: predictions below are for a {fmtNum(askedTokens, 0)}-token prompt inside a {fmtTokens(est.context_advice.context_tokens)}-token capacity.
                {est.context_advice.trained_context_tokens != null && <> The model was trained for {fmtTokens(est.context_advice.trained_context_tokens)}.</>}
              </div>
            )}
            <div className="preds">
              <Prediction label={"Decode" + suffix(vs?.decode_pct)} value={preds.decode_tps} provenance={provOf("decode_tps")} unit="tok/s" range={ranges?.decode_tps?.predicted} />
              <Prediction label={"Prefill (reading your prompt)" + suffix(vs?.prefill_pct)} value={preds.prefill_tps} provenance={provOf("prefill_tps")} unit="tok/s" range={ranges?.prefill_tps?.predicted} />
              <Prediction label={"Time to first token" + suffix(vs?.ttft_pct == null ? null : -vs.ttft_pct)} value={preds.ttft_seconds != null ? preds.ttft_seconds * 1000 : null} provenance={provOf("ttft_ms")} unit="ms" range={ranges?.ttft_ms?.predicted} />
              <Prediction label="Time to read the prompt" value={preds.prefill_time_seconds} provenance={preds.prefill_time_seconds != null ? "CALCULATED from measured prefill" : null} unit="s" format={fmtSeconds} />
              <Prediction label="Time to finish the reply" value={preds.response_seconds} provenance={preds.response_seconds != null ? "ESTIMATE from measured speed" : null} unit="s" format={fmtSeconds} />
              <Prediction label="GPU memory needed" value={preds.peak_vram_mib} provenance={est?.prediction_provenance?.peak_vram_mib ?? null} unit="MiB" />
            </div>
            {vs?.recommended && (
              <div className="muted small" style={{ marginBottom: 10 }}>
                Compared with your optimized settings: decode {fmtNum(vs.recommended.decode_tps, 1)} tok/s · prefill {fmtNum(vs.recommended.prefill_tps, 0)} tok/s · first token {fmtNum(vs.recommended.ttft_ms, 0)} ms.
                Your changes do not overwrite them.
              </div>
            )}
          </div>

          <div className="card inset">
            <h3>Will it fit? <span className="muted h-sub">calculated from the model file and the memory free right now</span></h3>
            {plan ? (
              <>
                <Row k="Verdict"><StatusPill status={plan.feasibility} /></Row>
                {limiting && LIMIT_TEXT[limiting] && <Row k="What it means"><span className="small">{LIMIT_TEXT[limiting]}</span></Row>}
                {(plan.warnings || []).map((w: string, i: number) => <div key={i} className="small warn-text">⚠ {w}</div>)}
                <Row k="GPU memory needed">{fmtNum(plan.summary?.vram_required_mib, 0)} MiB
                  {est?.hardware?.vram_free_mib != null && <span className="muted"> of {fmtNum(est.hardware.vram_free_mib, 0)} MiB free</span>}
                  <Prov p="CALCULATED" /></Row>
                <Row k="System RAM needed">{fmtNum(plan.summary?.ram_required_mib, 0)} MiB
                  {est?.hardware?.ram_available_mib != null && <span className="muted"> of {fmtNum(est.hardware.ram_available_mib, 0)} MiB free</span>}</Row>
                <Row k="Made up of">
                  <span className="small">
                    {plan.components?.weights_device_vram_mib != null
                      ? `${fmtNum(plan.components.weights_device_vram_mib, 0)} MiB model on GPU · ${fmtNum(plan.components.workspace_vram_mib, 0)} MiB working memory`
                      : `${fmtNum((plan.components?.weights_non_expert_vram_mib ?? 0) + (plan.components?.weights_expert_vram_mib ?? 0), 0)} MiB model on GPU · ${fmtNum(plan.components?.compute_buffers_mib_heuristic, 0)} MiB working memory (rough)`}
                    {" · "}{fmtNum(plan.components?.kv_vram_mib_at_capacity, 0)} MiB context cache
                    {plan.components?.expert_cache_vram_mib ? ` · ${fmtNum(plan.components.expert_cache_vram_mib, 0)} MiB expert cache` : ""}
                    {" · "}{fmtNum(plan.components?.vram_reserve_mib, 0)} MiB kept free for the desktop
                  </span>
                </Row>
                {(plan.backend_limits || []).map((l: string, i: number) => <div key={i} className="muted small">· {l}</div>)}
                {(plan.summary?.uncertainty || []).map((u: string, i: number) => <div key={i} className="muted small">? {u}</div>)}
                {est?.placement_recommendation?.recommendation && (
                  <>
                    <Row k="A setting that should fit"><span className="small">{describeConfig(est.placement_recommendation.recommendation.config, backendId)}</span></Row>
                    <Btn onClick={() => {
                      const c = est.placement_recommendation.recommendation.config;
                      edited.current = true;
                      setCtx(c.context_tokens); setCpuMoe(!!c.cpu_moe); setMoeCache(c.moe_cache_mib || 0);
                      setGpuLayers(c.gpu_layers ?? 999); setKvK(c.kv_k || "auto"); setKvV(c.kv_v || "auto"); setNCpuMoe(null);
                    }}>Use these settings</Btn>
                  </>
                )}
              </>
            ) : <p className="muted">Select a model to see the estimate.</p>}
          </div>
        </div>
      </div>

      {runningThisModel && mp?.complete && plannerGap && (
        <div className="card">
          <h2>Actual memory in use <span className="muted h-sub">reported by the engine for the model that is running now</span>
            {Object.values(plannerGap).some((g: any) => g && Math.abs(g.delta_pct) > 25) && <span className="pill warn" style={{ marginLeft: 8 }}>estimates were off by more than 25% for parts below</span>}
          </h2>
          <table className="tbl">
            <thead><tr><th>Part</th><th>Estimated</th><th>Actual</th><th>Estimate quality</th></tr></thead>
            <tbody>
              {Object.entries(plannerGap).map(([k, g]: [string, any]) => !g ? null : (
                <tr key={k}>
                  <td>{GAP_LABELS[k] || k.replace(/_/g, " ")}</td>
                  <td>{fmtNum(g.predicted_mib, 0)} MiB</td>
                  <td>{fmtNum(g.measured_mib, 0)} MiB</td>
                  <td className="small"><span className={`pill ${g.accuracy === "within 10%" ? "ok" : "warn"}`}>{g.accuracy}</span>{g.delta_pct != null && ` ${g.delta_pct > 0 ? "+" : ""}${fmtNum(g.delta_pct, Math.abs(g.delta_pct) < 10 ? 1 : 0)}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="muted small">"Estimated" comes from the model file; "Actual" is what the engine says it allocated. Where they disagree, the estimate needs work — the actual number is the truth.</div>
        </div>
      )}

      <details className="card">
        <summary className="muted small">Compare these settings with what is running</summary>
        <table className="tbl">
          <thead><tr><th>Setting</th><th>These settings</th><th>Running now</th></tr></thead>
          <tbody>
            {applied ? compare.map((c) => (
              <tr key={c.k}><td>{c.k}</td><td>{String(c.a)}</td><td className={same(c.a, c.b) ? "" : "diff"}>{String(c.b)}</td></tr>
            )) : <tr><td colSpan={3} className="muted">No model is running.</td></tr>}
          </tbody>
        </table>
        {applied && <Btn onClick={() => api.runtimeStop().catch((e) => setNote({ kind: "error", text: errMsg(e) }))} disabled={!!runtime?.blocked_by}>Stop the running model</Btn>}
      </details>
    </div>
  );
}
