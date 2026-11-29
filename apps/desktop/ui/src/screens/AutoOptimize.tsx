import React, { useEffect, useMemo, useState } from "react";
import { accessories, api, describeConfig, errMsg, fmtBytes, fmtNum, fmtTokens, OBJECTIVES, OBJECTIVE_METRIC, runnable, usePoll } from "../api";
import { Banner, Btn, Prov, Row, StageBar, Stat, StatusPill } from "../components";

type Job = { id: string; artifactId: string; objective: string; startedAt: number; context: number };
const STORAGE_KEY = "nis.optimize.job";

// Default context the search runs at; the user can raise it (Phase 15 B3/A5) — a slow
// context is warned about, never blocked. max_context climbs to the chosen ceiling.
const SEARCH_CONTEXT = 4096;
const CTX_SEARCH_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
// Where a search for the longest context stops climbing (backend limit is 1M).
const MAX_CONTEXT_CHOICES = [16384, 32768, 65536, 131072, 262144, 524288, 1048576];
// Phase 15 A5 — the shape of use the measurements should reflect. The context that is
// optimal for a long document is not optimal for chat.
const WORKLOADS: { key: string; label: string; detail: string }[] = [
  { key: "balanced", label: "Typical use", detail: "A medium prompt and a medium reply" },
  { key: "short", label: "Short questions", detail: "A short prompt and a short reply" },
  { key: "long_prompt", label: "Long documents in", detail: "A long prompt, short reply — prefill dominates" },
  { key: "long_response", label: "Long replies out", detail: "A short prompt, long reply — decode dominates" },
  { key: "chat", label: "Interactive chat", detail: "Medium prompt and reply, first token matters" },
  { key: "throughput", label: "Batch / throughput", detail: "Large workloads, total time matters most" },
];

function loadJob(): Job | null {
  try { const j = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"); return j && j.id ? j : null; } catch { return null; }
}

const BENCH_STAGES = new Set(["trial", "trial_done", "refine", "refine_done", "skip"]);
const UI_STAGES = ["Inspecting", "Preparing", "Benchmarking", "Validating", "Selecting", "Saving"];

function stageIndex(e: any): number {
  if (e.stage === "inspect") return 0;
  if (e.stage === "prepare" || e.stage === "plan") return 1;
  if (BENCH_STAGES.has(e.stage)) return 2;
  if (String(e.stage).startsWith("verify")) return 3;
  if (e.stage === "select") return 4;
  if (e.stage === "done") return 5;
  return -1;
}

/** The objective's own numbers for two measured runs, so the comparison is apples to apples. */
function objectivePair(objective: string, a: any, b: any): { label: string; a: number | null; b: number | null; higherIsBetter: boolean } | null {
  const key: string = {
    balanced: "total_wall_s", speed: "decode_tps", prefill: "prefill_tps", ttft: "ttft_ms",
    max_context: "minimum_tested_fill", server: "server_tps",
  }[objective] || "total_wall_s";
  const metric = OBJECTIVE_METRIC[objective] || OBJECTIVE_METRIC.balanced;
  return { label: metric.label, higherIsBetter: metric.higherIsBetter, a: a?.[key] ?? null, b: b?.[key] ?? null };
}

function fmtMetric(objective: string, v: number | null): string {
  if (v === null || v === undefined) return "—";
  if (objective === "balanced") return `${v.toFixed(2)} s`;
  if (objective === "ttft") return `${fmtNum(v, 0)} ms`;
  if (objective === "max_context") return fmtTokens(v);
  return `${fmtNum(v, 1)} tok/s`;
}

const REASON_TEXT: Record<string, string> = {
  "no eligible trial": "No configuration produced a reply NIS could verify and measure, so there is nothing to choose from yet:",
  "no verified fill": "No context size could be verified with real work: the climb stopped at the first capacity that failed.",
  "reference verification failed": "The reference measurement did not repeat consistently, so configurations could not be compared fairly. Run Auto Optimize again when the computer is otherwise idle.",
  canceled: "Optimization was canceled. Everything measured before the cancel is kept below and in the benchmark history.",
  failed: "The optimization itself failed. Everything measured before the failure is kept below and in the benchmark history.",
  "execution identity unavailable or changed during verification": "The model file, engine or hardware changed while measurements were being taken, so the results were discarded.",
};

const RUN_STATUS_TEXT: Record<string, string> = {
  COMPLETED_WITH_WINNER: "Completed: a verified winner was found and saved.",
  COMPLETED_BASELINE_RETAINED: "Completed: every challenger was measured and none beat the settings below by a verified margin, so they remain the best.",
  COMPLETED_NO_VALID_CANDIDATE: "Completed, but no configuration produced a verified result. The measurements and the reasons are kept below.",
  CANCELLED: "Canceled. Everything measured before the cancel was kept.",
  FAILED: "The optimization failed. Everything measured before the failure was kept.",
  INTERRUPTED: "The application was closed while this optimization was running. Everything measured before that was kept.",
};

export function AutoOptimize({ selectedModel, onNavigate, onRestoreBest, runtime }: any) {
  const backends = usePoll<any[]>(() => api.backends(), 15000) || [];
  const [artifactId, setArtifactId] = useState(selectedModel || "");
  const [objective, setObjective] = useState("balanced");
  const [searchContext, setSearchContext] = useState(SEARCH_CONTEXT);
  const [workload, setWorkload] = useState("balanced");
  const [maxContext, setMaxContext] = useState(32768);
  // Phase 21: which engine(s) to measure — "auto" benchmarks every compatible
  // installed engine and keeps the verified winner; a named engine measures that one.
  const [engine, setEngine] = useState("auto");
  // Phase 22: what "best" means for this session.
  const [preference, setPreference] = useState("fastest_inference");
  const engineList = usePoll<any>(() => api.modelEngines(artifactId, preference), 20000,
                                  !!artifactId, `${artifactId}:${preference}`);
  const [job, setJob] = useState<Job | null>(loadJob);
  const [status, setStatus] = useState<any>(null);
  // The model list is refreshed the moment a run finishes, so the model's chip ("verified here")
  // agrees with the result on screen instead of lagging behind by one poll.
  const allModels = usePoll<any[]>(() => api.localModels(), 8000, true, status?.done) || [];
  const models = runnable(allModels);
  const foundAccessories = accessories(allModels);
  const [err, setErr] = useState<string | null>(null);
  const [, setClock] = useState(0);

  // --- "compare engines" and conversion (advanced) ---------------------------
  const [compBackends, setCompBackends] = useState<string[]>(["llama.cpp"]);
  const [compJob, setCompJob] = useState<string | null>(null);
  const [compStatus, setCompStatus] = useState<any>(null);
  const [prepStage, setPrepStage] = useState<string | null>(null);
  const [prepInfo, setPrepInfo] = useState<any[]>([]);
  const [convertJob, setConvertJob] = useState<string | null>(null);
  const convertStatus = usePoll<any>(() => api.convertStatus(convertJob!), 3000, !!convertJob);
  const [convertResult, setConvertResult] = useState<any>(null);
  const profiles = usePoll<any[]>(() => api.profiles(), 15000) || [];
  // Past runs for this model, newest first, including failed and interrupted ones.
  const [allHistory, setAllHistory] = useState(false);
  const historyRows = usePoll<any[]>(() => api.optimizeHistory(allHistory ? undefined : artifactId).then((h: any) => h.runs),
    15000, allHistory || !!artifactId, JSON.stringify([artifactId, allHistory, status?.done])) || [];
  const history = historyRows.filter(r => allHistory || r.artifact_id === artifactId);

  useEffect(() => { if (convertStatus && !convertStatus.running) setConvertResult(convertStatus); }, [convertStatus]);

  useEffect(() => {
    if (selectedModel && !job) setArtifactId(selectedModel);
  }, [selectedModel]);
  useEffect(() => {
    if (!models.length) return;
    const current = models.find((m: any) => m.id === artifactId);
    if (current?.present) return;
    const first = models.find((m: any) => m.present);
    if (first) setArtifactId(first.id);
  }, [models, artifactId]);

  useEffect(() => {
    if (!job) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    setArtifactId(job.artifactId);
    const poll = async () => {
      try {
        const next = await api.optimizeStatus(job.id);
        if (!active) return;
        setStatus(next);
        if (next.done) return;
      } catch (e: any) {
        if (!active) return;
        if (e?.status === 404) {
          localStorage.removeItem(STORAGE_KEY);
          setJob(null);
          return;
        }
        setErr(errMsg(e));
      }
      timer = setTimeout(poll, 1500);
    };
    void poll();
    return () => { active = false; clearTimeout(timer); };
  }, [job]);

  const running = !!job && !status?.done;
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setClock((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [running]);

  const model = models.find((m: any) => m.id === artifactId);
  const backendById = useMemo(() => Object.fromEntries(backends.map((b: any) => [b.backend_id, b])), [backends]);
  const primaryBackend = model?.artifact_kind === "ninfer" ? "ninfer" : "llama.cpp";
  const primary = backendById[primaryBackend];
  // Start from the context the pre-download prediction planned, when there is one:
  // Stage A hands its starting point to Stage B (the search still measures everything).
  useEffect(() => {
    const predicted = model?.predicted?.context_tokens;
    if (predicted && objective !== "max_context") setSearchContext(predicted);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model?.id]);

  const start = async (refresh = false) => {
    setErr(null);
    try {
      const context = objective === "max_context" ? maxContext : searchContext;
      const r = await api.startOptimize({ artifact_id: artifactId, objective, context_tokens: context, workload, refresh, engine, preference });
      const nj: Job = { id: r.job_id ?? r.optimize_id, artifactId, objective, startedAt: Date.now(), context };
      setStatus(null); setJob(nj);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(nj));
    } catch (e) { setErr(errMsg(e)); }
  };

  const runModel = async () => {
    if (!status?.result?.profile_id) return;
    setErr(null);
    try { await api.applyProfile(status.result.profile_id); onNavigate("chat", artifactId); } catch (e) { setErr(errMsg(e)); }
  };

  // ---- stage progress -------------------------------------------------------
  const events: any[] = status?.events || status?.result?.events || [];
  const result = status?.result;
  const stages = useMemo(() => {
    const furthest = events.reduce((acc, e) => Math.max(acc, stageIndex(e)), -1);
    const current = furthest < 0 ? 0 : Math.min(furthest, 4);
    const lastBench = [...events].reverse().find((e) => BENCH_STAGES.has(e.stage) && e.total);
    const lastVerify = [...events].reverse().find((e) => String(e.stage).startsWith("verify"));
    const notes: Record<number, React.ReactNode> = {
      0: "Reading the model file, engine and hardware",
      1: "Checking the engine is ready and listing configurations to test",
      2: lastBench ? `Measuring ${lastBench.engine ? `${lastBench.engine}: ` : ""}configuration ${lastBench.done} of ${lastBench.total}: ${describeConfig(lastBench.config, lastBench.engine || status?.result?.backend_id)}` : "Measuring each configuration",
      3: lastVerify ? `Repeating measurements for a fair comparison: ${lastVerify.engine ? `${lastVerify.engine}: ` : ""}${describeConfig(lastVerify.config, lastVerify.engine || status?.result?.backend_id)}` : "Repeating the best candidates",
      4: "Choosing the fastest configuration that passed every check",
      5: "Saving the verified settings",
    };
    return UI_STAGES.map((label, i): { label: string; state: "done" | "active" | "pending"; note?: React.ReactNode } => ({
      label,
      state: status?.done ? "done" : i < current ? "done" : i === current ? "active" : "pending",
      note: notes[i],
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [events, status?.done]);
  const elapsed = job ? Math.max(0, Math.round(((status?.done ? job.startedAt + (result?.elapsed_s || 0) * 1000 : Date.now()) - job.startedAt) / 1000)) : 0;

  // ---- result interpretation ------------------------------------------------
  const runStatus: string | null = status?.status
    || (status?.done && result ? (result.ok
      ? // A cross-engine run that picked and saved a winner is a WINNER even when the
        // winning engine's own internal conclusion said its baseline held (Phase 22 defect).
        ((result.cross_engine && result.winner && result.profile_id && !result.reused)
          || (!result.cross_engine && !((result.conclusion || "").includes("retained")) && result.winner)
          ? "COMPLETED_WITH_WINNER" : "COMPLETED_BASELINE_RETAINED")
      : (result.reason === "canceled" ? "CANCELLED" : "COMPLETED_NO_VALID_CANDIDATE")) : null);
  const winner = result?.winner;
  const pair = winner ? objectivePair(job?.objective || "balanced", winner, result.baseline) : null;
  const improvement = pair && pair.a != null && pair.b
    ? (pair.higherIsBetter ? (pair.a - pair.b) / pair.b : (pair.b - pair.a) / pair.b) * 100 : null;
  const winnerLabel = result?.engine || result?.backend_id || primaryBackend;
  const comparison: any[] = result?.comparison || [];
  const notTested = useMemo(() => {
    if (!result?.ok || !model) return [];
    return backends.filter((b: any) => b.backend_id !== result.backend_id).map((b: any) => {
      if (b.backend_id === "maya") return { id: b.backend_id, why: "can only be measured by attaching to a Maya server; it cannot be tuned by NIS" };
      if (!b.present) return { id: b.backend_id, why: "not installed" };
      if (b.backend_id === "ninfer") return { id: b.backend_id, why: model.artifact_kind === "ninfer" ? "not searched" : "runs a converted copy of a model; none was prepared for this run" };
      return { id: b.backend_id, why: "not searched" };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backends, result, model]);

  // ---- advanced: backend comparison ----------------------------------------
  const prepareBackends = async (id: string, list: string[]): Promise<Record<string, string>> => {
    const ready: Record<string, string> = {};
    const infos: any[] = [];
    for (const b of list) {
      setPrepStage(`Preparing ${b}…`);
      try {
        const r = await api.prepare(id, b);
        infos.push({ backend: b, ...r });
        if (r.status === "READY") ready[b] = r.artifact_id || id;
      } catch (e) { infos.push({ backend: b, status: "ERROR", reason: errMsg(e) }); }
    }
    setPrepInfo(infos);
    return ready;
  };

  const runCompetition = async () => {
    setErr(null); setCompStatus(null);
    try {
      const ready = await prepareBackends(artifactId, compBackends);
      if (!Object.keys(ready).length) { setErr("No selected engine is ready for this model — see the preparation notes below."); return; }
      const perBackendConfig: Record<string, any> = {};
      for (const b of Object.keys(ready)) {
        const saved = profiles.find((p: any) => p.artifact_id === ready[b] && p.backend_id === b && p.validation_state === "validated");
        if (saved) { perBackendConfig[b] = JSON.parse(saved.config_json); continue; }
        // No measured settings yet: start from a placement the planner can judge.
        // The two host budgets are the pair that served on the reference machine for ninfer.
        perBackendConfig[b] = b === "ninfer" ? { cpu_moe: true, expert_host_mib: 6144, host_kv_mib: 1024 } : { gpu_layers: null };
      }
      const r = await api.startCompetition({ artifact_id: artifactId, backends: Object.keys(ready), artifacts_by_backend: ready, contexts: [4096, 8192], repeats: 2, per_backend_config: perBackendConfig });
      setCompJob(r.job_id ?? r.competition_id);
    } catch (e) { setErr(errMsg(e)); }
  };

  const compPolled = usePoll<any>(() => api.competitionStatus(compJob!), 2000, !!compJob && compStatus?.status !== "done" && compStatus?.status !== "error" && compStatus?.status !== "canceled");
  useEffect(() => { if (compPolled) setCompStatus(compPolled); }, [compPolled]);

  const convertNow = async (id: string) => {
    setErr(null); setConvertResult(null);
    try {
      const r = await api.startConversion(id);
      setConvertJob(r.convert_id);
      setPrepStage("Converting a copy of this model for ninfer on the CPU. This can take a long time; the original file is not modified.");
    } catch (e) { setErr(errMsg(e)); }
  };

  const trials: any[] = result?.results || [];
  const skipped: any[] = result?.skipped || [];
  const compResult = compStatus?.result;

  return (
    <div className="screen">
      <h1>Auto Optimize <span className="muted h-sub">finds the fastest settings for a model on this computer by measuring them</span></h1>
      {err && <Banner kind="error">{err}</Banner>}

      <div className="card">
        <h2>1. Choose a model and what to optimize for</h2>
        {!models.some((m: any) => m.present) &&
          <Banner kind="info">No models yet. <Btn onClick={() => onNavigate("discover")}>Find a model to download</Btn> or add a folder of models you already have in <Btn onClick={() => onNavigate("mymodels")}>My Models</Btn>.</Banner>}
        <Row k="Model">
          <select value={artifactId} onChange={(e) => {
            localStorage.removeItem(STORAGE_KEY);
            setJob(null); setStatus(null); setArtifactId(e.target.value);
          }} disabled={running}>
            {models.map((m: any) => (
              <option key={m.id} value={m.id} disabled={!m.present}>
                {m.file_name}{m.is_moe ? " · MoE" : ""}{m.present ? "" : " (file missing)"}
              </option>
            ))}
          </select>
        </Row>
        {model && (
          <Row k="About">
            <span className="muted small">
              {model.inspection?.arch || "unknown architecture"}{model.inspection?.quant ? ` · ${model.inspection.quant}` : ""}
              {model.size_bytes ? ` · ${fmtBytes(model.size_bytes)}` : ""}
              {model.inspection?.n_experts ? ` · ${model.inspection.n_experts} experts` : ""}
              {model.shard_count > 1 ? ` · ${model.shard_count} files` : ""}
            </span>
          </Row>
        )}
        <Row k="Engine">
          {engineList?.engines?.length ? (
            <span>
              <label className="chip" title="Measure every compatible installed engine and keep the verified winner">
                <input type="radio" name="engine" checked={engine === "auto"} onChange={() => setEngine("auto")} disabled={running} />
                {" "}Auto <span className="muted small">
                  {engineList.recommended ? `— starts with ${engineList.recommended.engine_id} (${engineList.recommended.confidence})` : ""}
                </span>
              </label>
              {engineList.engines.map((e: any) => (
                <label key={e.engine_id} className="chip" title={`${e.reason}${e.verified ? ` · measured ${fmtNum(e.verified.decode_tps, 1)} tok/s decode` : ""}`}
                       style={{ opacity: e.available ? 1 : 0.55 }}>
                  <input type="radio" name="engine" checked={engine === e.engine_id}
                         onChange={() => setEngine(e.engine_id)} disabled={running || !e.available} />
                  {" "}{e.name}
                  {e.available ? (
                    e.measured_here
                      ? <span className="pill ok" style={{ marginLeft: 6 }}>VERIFIED {fmtNum(e.verified.decode_tps, 1)} tok/s</span>
                      : <span className="pill muted" style={{ marginLeft: 6 }}>compatible</span>
                  ) : <span className="pill err" style={{ marginLeft: 6 }}>unavailable</span>}
                  {engineList.recommended?.engine_id === e.engine_id && engine === "auto" &&
                    <span className="small" style={{ marginLeft: 6 }}>recommended first</span>}
                </label>
              ))}
            </span>
          ) : (
            <span className="muted small">checking which installed engines can run this model…</span>
          )}
          {model && Object.entries(model.compat || {}).map(([id, c]: [string, any]) => (
            <span key={id} className="chip">
              <StatusPill status={c.status} title={c.reason} /> <span className="small">{id}</span>
            </span>
          ))}
        </Row>
        {engine === "auto" && (
          <Row k="">
            <span className="muted small">
              Auto measures every compatible installed engine — here: {(engineList?.engines || []).filter((e: any) => e.available).map((e: any) => e.name).join(" and ") || "…"} —
              with the same workload, and keeps the fastest verified one. A recommendation without a verified comparison is only a starting guess; Auto Optimize is what establishes the winner.
            </span>
          </Row>
        )}
        {primary && !primary.present && (
          <Banner kind="warn">The {primaryBackend} engine is not installed, so this model cannot run yet. <Btn onClick={() => onNavigate("diag")}>Install it under Engines &amp; Diagnostics</Btn></Banner>
        )}
        <Row k="Optimize for">
          <select value={objective} onChange={(e) => setObjective(e.target.value)} disabled={running} aria-label="Objective">
            {OBJECTIVES.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
          </select>
          <span className="muted small">{OBJECTIVES.find((o) => o.key === objective)?.detail}</span>
        </Row>
        {engine === "auto" && (
          <Row k="Best means">
            <select value={preference} onChange={(e) => setPreference(e.target.value)} disabled={running} aria-label="Engine preference">
              <option value="fastest_inference">Fastest inference</option>
              <option value="fastest_first_response">Fastest first response</option>
              <option value="memory_efficient">Memory efficient</option>
            </select>
            <span className="muted small">
              {preference === "fastest_first_response"
                ? "ranks engines by load time + first token, so a slow-loading engine is not picked for quick requests"
                : preference === "memory_efficient"
                ? "ranks engines by the memory their load really reserved (GPU + RAM)"
                : "ranks engines by measured decode speed (load time is not counted)"}
            </span>
          </Row>
        )}
        {objective !== "max_context" && (
          <Row k="At context size">
            <select value={searchContext} onChange={(e) => setSearchContext(+e.target.value)} disabled={running} aria-label="Context to optimize at">
              {(CTX_SEARCH_CHOICES.includes(searchContext)
                ? CTX_SEARCH_CHOICES : [...CTX_SEARCH_CHOICES, searchContext].sort((a, b) => a - b)).map((c) => (
                <option key={c} value={c}>{fmtTokens(c)} tokens{c >= 65536 ? " · slow" : ""}</option>
              ))}
            </select>
            <input type="number" min={1024} step={1024} value={searchContext} aria-label="Custom context tokens"
                   onChange={(e) => { const v = Number(e.target.value); if (v >= 1024) setSearchContext(Math.min(v, 1048576)); }}
                   style={{ width: 96, marginLeft: 8 }} disabled={running} />
            <span className="muted small">the settings are optimized for this conversation size; large sizes warn but are never blocked</span>
          </Row>
        )}
        {objective !== "max_context" && objective !== "server" && (
          <Row k="Workload shape">
            <select value={workload} onChange={(e) => setWorkload(e.target.value)} disabled={running} aria-label="Workload shape">
              {WORKLOADS.map((w) => <option key={w.key} value={w.key}>{w.label}</option>)}
            </select>
            <span className="muted small">{WORKLOADS.find((w) => w.key === workload)?.detail}</span>
          </Row>
        )}
        {objective === "max_context" && (
          <Row k="Search up to">
            <select value={maxContext} onChange={(e) => setMaxContext(+e.target.value)} disabled={running} aria-label="Maximum context to search">
              {MAX_CONTEXT_CHOICES.map((c) => <option key={c} value={c}>{fmtTokens(c)} tokens</option>)}
            </select>
          </Row>
        )}
        <Row k="What happens">
          <span className="muted small">
            {engine === "auto"
              ? "NIS measures every compatible installed engine (focused candidate sets per engine), then keeps the fastest verified one."
              : `NIS tries a set of configurations on ${engine} (placement, expert location, memory budgets), measuring real speed for each.`}
            {" "}Small models take a few minutes; a large model on a small graphics card can take up to about an hour.
            Every candidate must answer correctly before its speed counts. Chat is paused while it runs.
          </span>
        </Row>
        <div className="toolbar">
          <Btn kind="primary" onClick={() => start()} disabled={!artifactId || running || !model?.present || !primary?.present}
               ariaLabel={`Start optimizing ${model?.file_name || "the selected model"}`}>
            AUTO OPTIMIZE
          </Btn>
          {job && !running && status && <Btn onClick={() => start(true)} disabled={!artifactId}>Optimize again</Btn>}
          {running && <Btn kind="danger" onClick={() => job && api.cancelOptimize(job.id).catch((e) => setErr(errMsg(e)))}>Cancel</Btn>}
        </div>
      </div>

      {running && job && (
        <div className="card">
          <h2>2. Optimizing <span className="muted h-sub">started {elapsed ? `${Math.floor(elapsed / 60)}m ${elapsed % 60}s ago` : ""} · you can leave this screen; it keeps going</span></h2>
          <StageBar stages={stages} />
        </div>
      )}

      {status?.done && result && (
        <div className="card">
          <h2>{runStatus === "COMPLETED_WITH_WINNER" ? "2. Optimized performance"
            : runStatus === "COMPLETED_BASELINE_RETAINED" ? "2. Best configuration retained"
            : runStatus === "COMPLETED_NO_VALID_CANDIDATE" ? "2. No verified winner"
            : "2. Optimization stopped"}
            {runStatus && <span className={`pill ${runStatus === "COMPLETED_WITH_WINNER" || runStatus === "COMPLETED_BASELINE_RETAINED" ? "ok" : runStatus === "COMPLETED_NO_VALID_CANDIDATE" ? "warn" : "err"}`}
              style={{ marginLeft: 10 }} title={RUN_STATUS_TEXT[runStatus]}>{runStatus === "COMPLETED_WITH_WINNER" ? "WINNER VERIFIED" : runStatus === "COMPLETED_BASELINE_RETAINED" ? "BASELINE KEPT" : runStatus === "COMPLETED_NO_VALID_CANDIDATE" ? "NO VERIFIED WINNER" : runStatus}</span>}
          </h2>
          {runStatus && runStatus !== "COMPLETED_WITH_WINNER" && (
            <Banner kind={runStatus === "COMPLETED_BASELINE_RETAINED" ? "info" : "warn"}>
              <b>{runStatus === "COMPLETED_BASELINE_RETAINED" ? "Best configuration retained." : "Settings were not changed."}</b>
              {" "}{RUN_STATUS_TEXT[runStatus] || REASON_TEXT[result.reason] || result.reason || status.error || ""}
              {result.detail ? ` ${result.detail}` : ""}
            </Banner>
          )}
          {!result.ok && (
            <>
              <Banner kind="warn">
                <b>Settings were not changed.</b> {REASON_TEXT[result.reason] || `Optimization could not finish: ${result.reason || status.error || "unknown reason"}`}{result.detail ? ` ${result.detail}` : ""}
              </Banner>
              {trials.length > 0 && (
                <details style={{ marginBottom: 8 }} open={!result.failed?.length}>
                  <summary className="muted small">What was measured anyway ({trials.length} configurations; kept in the benchmark history)</summary>
                  <table className="tbl">
                    <thead><tr><th>Configuration</th><th>Decode</th><th>Prefill</th><th>Outcome</th></tr></thead>
                    <tbody>
                      {trials.map((t: any, i: number) => (
                        <tr key={i}>
                          <td className="small">{describeConfig(t.config, result.backend_id)}</td>
                          <td>{t.decode_tps ? fmtNum(t.decode_tps, 1) : "—"}</td>
                          <td>{t.prefill_tps ? fmtNum(t.prefill_tps, 0) : "—"}</td>
                          <td className="small">{t.error ? <span className="pill err">FAILED</span> : t.score == null ? <span className="pill muted">NOT VALID</span> : <span className="pill ok">measured</span>}
                            {t.error && <span className="muted"> {t.error.slice(0, 180)}</span>}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              )}
              {(result.failed || []).length > 0 && (
                <table className="tbl">
                  <thead><tr><th>Configuration</th><th>What happened</th></tr></thead>
                  <tbody>
                    {(result.failed || trials.filter((t) => t.error)).map((t: any, i: number) => (
                      <tr key={i}>
                        <td className="mono small">{describeConfig(t.config, result.backend_id)}</td>
                        <td className="small">{(t.error || (t.logs || []).slice(-1)[0] || "failed").toString().slice(0, 220)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </>
          )}
          {result.ok && winner && (
            <>
              {result.reused && <Banner kind="info">Reused earlier measurements of this model on the same engine and hardware ({result.reuse_reason || "still valid"}). Choose <b>Optimize again</b> to re-measure.</Banner>}
              {result.conclusion === "longest-verified-fill" && (
                <Banner kind="info">Longest verified context: this configuration carried a real workload of at least{" "}
                  <b>{fmtTokens(winner.minimum_tested_fill)} filled tokens</b> across its verification repeats.</Banner>
              )}
              <div className="opt-card">
                <div className="opt-title">Best verified performance
                  <span className="prov prov-measured">MEASURED · VERIFIED {winner.repeats_ok ? `× ${winner.repeats_ok}` : ""}</span>
                </div>
                <div className="opt-grid">
                  <Stat value={fmtNum(winner.decode_tps, 1)} label="decode tok/s" />
                  <Stat value={fmtNum(winner.prefill_tps, 0)} label="prefill tok/s" />
                  <Stat value={fmtNum(winner.ttft_ms, 0)} label="first token ms" />
                  <Stat value={fmtTokens(result.context_tokens)} label="configured context" />
                  <Stat value={fmtNum(winner.peak_vram_mib, 0)} label="VRAM peak MiB" />
                  <Stat value={winnerLabel} label="engine" />
                </div>
                <div className="muted small" style={{ marginTop: 8 }}>
                  Real measurements on this computer, with a {fmtNum(winner?.prompt_tokens ?? result.workload?.prompt_tokens, 0)}-token prompt and a {fmtNum(winner?.output_tokens ?? result.workload?.output_tokens, 0)}-token reply (as the engine counted them).
                  This configuration was selected for the requested goal.
                </div>
              </div>

              <h3>Why these settings</h3>
              <p className="small" style={{ marginTop: 0 }}>
                <b>{describeConfig(winner.config, result.backend_id)}</b>.
                {" "}{pair?.a != null && pair?.b != null && improvement !== null && Math.abs(improvement) >= 2
                  ? `${Math.abs(improvement).toFixed(0)}% ${improvement > 0 ? "better" : "worse"} ${pair.label} than the engine's default settings (${fmtMetric(job?.objective || "balanced", pair.b)} default, ${fmtMetric(job?.objective || "balanced", pair.a)} optimized).`
                  : `Already about as good as the engine's default settings for ${pair?.label || "this goal"}; nothing tested was clearly faster, so the verified settings are kept.`}
                {" "}Verified with {result.coverage?.verified_repeats ?? winner.repeats_ok} repeated measurements.
              </p>

              <details>
                <summary className="muted small">What was tested ({result.coverage?.candidates_run ?? trials.length} configurations measured, {result.coverage?.candidates_skipped_by_planner ?? skipped.length} skipped as not fitting)</summary>
                <table className="tbl">
                  <thead><tr><th>Configuration</th><th>Decode</th><th>Prefill</th><th>Outcome</th></tr></thead>
                  <tbody>
                    {trials.map((t: any, i: number) => (
                      <tr key={i} className={t.config && JSON.stringify(t.config) === JSON.stringify(winner.config) ? "tr-active" : ""}>
                        <td className="small">{describeConfig(t.config, result.backend_id)}</td>
                        <td>{t.decode_tps ? fmtNum(t.decode_tps, 1) : "—"}</td>
                        <td>{t.prefill_tps ? fmtNum(t.prefill_tps, 0) : "—"}</td>
                        <td className="small">{t.error ? <span className="pill err">FAILED</span> : t.score == null ? <span className="pill muted">NOT VALID</span>
                          : JSON.stringify(t.config) === JSON.stringify(winner.config) ? <span className="pill ok">SELECTED</span> : <span className="pill muted">measured</span>}</td>
                      </tr>
                    ))}
                    {skipped.map((s: any, i: number) => (
                      <tr key={`s${i}`}>
                        <td className="small">{describeConfig(s.config, result.backend_id)}</td>
                        <td colSpan={2}>—</td>
                        <td className="small muted">skipped: {s.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="muted small" style={{ marginTop: 6 }}>
                  {comparison.length > 1
                    ? `Engines measured: ${comparison.map((ce: any) => ce.engine).join(", ")}; the fastest verified one won.`
                    : `Engine tested: ${result.backend_id || result.engine}.`}
                  {notTested.length > 0 && <> Not tested: {notTested.filter((n) => !comparison.some((ce: any) => ce.engine === n.id))
                    .map((n) => `${n.id} (${n.why})`).join("; ")}.</>}
                </p>
              </details>

              {comparison.length > 1 && (
                <>
                  <h3>Engines compared <span className="muted h-sub">same workload, same checks, measured now</span></h3>
                  <table className="tbl">
                    <thead><tr><th>Engine</th><th>Outcome</th><th>Decode</th><th>Prefill</th><th>First token</th></tr></thead>
                    <tbody>
                      {comparison.map((ce: any) => (
                        <tr key={ce.engine} className={ce.engine === winnerLabel ? "tr-active" : ""}>
                          <td className="small">{ce.engine}{ce.engine === winnerLabel ? <span className="pill ok" style={{ marginLeft: 6 }}>SELECTED</span> : null}</td>
                          <td className="small">
                            {ce.reused ? <span className="pill muted">reused</span>
                              : ce.ok ? <span className="pill ok">{(ce.conclusion || "measured").includes("retained") ? "measured" : "verified"}</span>
                              : <span className="pill err">no verified result</span>}
                            {!ce.ok && ce.reason && <span className="muted"> {String(ce.reason).slice(0, 140)}</span>}
                            {ce.conclusion?.includes("retained") && ce.ok && !ce.reused &&
                              <span className="muted"> {ce.decode_tps ? `its best setting measured ${fmtNum(ce.decode_tps, 1)} tok/s` : ""}</span>}
                          </td>
                          <td>{ce.decode_tps ? fmtNum(ce.decode_tps, 1) : "—"}</td>
                          <td>{ce.prefill_tps ? fmtNum(ce.prefill_tps, 0) : "—"}</td>
                          <td>{ce.ttft_ms ? fmtNum(ce.ttft_ms, 0) : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="muted small" style={{ marginTop: 6 }}>
                    Every engine that can run this model was measured with identical work and the same correctness gates;
                    the fastest verified one was saved and will be used for Run.
                  </p>
                </>
              )}

              <div className="toolbar">
                <Btn kind="primary" onClick={runModel} disabled={!result.profile_id || runtime?.blocked_by}>RUN MODEL</Btn>
                <Btn onClick={() => result.profile_id && onRestoreBest(result.profile_id)} disabled={!result.profile_id}>RESTORE BEST SETTINGS</Btn>
              </div>
              <div className="muted small">Run loads the model with the verified settings. Restore puts them into Advanced Settings, where you can change them and see the predicted effect.</div>
            </>
          )}
        </div>
      )}

      {foundAccessories.length > 0 && (
        <Banner kind="info">
          Also found, not models by themselves: {foundAccessories.map((m: any) => m.file_name).join(", ")}.
          These are vision projectors that belong beside a model. Image input is not verified in NIS, so they are not run.
        </Banner>
      )}

      <details className="card">
        <summary className="muted">Advanced: compare engines or prepare this model for ninfer</summary>
        <h2 style={{ marginTop: 10 }}>Compare engines <span className="muted h-sub">the same test on each engine that can run this model</span></h2>
        <Row k="Engines">
          {backends.filter((b: any) => b.present && b.managed).map((b: any) => (
            <label key={b.backend_id} className="chip">
              <input type="checkbox" checked={compBackends.includes(b.backend_id)}
                     onChange={(e) => setCompBackends(e.target.checked ? [...compBackends, b.backend_id] : compBackends.filter((x) => x !== b.backend_id))} />
              {" "}{b.backend_id}
            </label>
          ))}
        </Row>
        <Btn onClick={runCompetition} disabled={!artifactId || !compBackends.length || running || runtime?.blocked_by}>Run engine comparison</Btn>
        {compJob && compStatus && !["done", "error", "canceled"].includes(compStatus.status) && <Btn kind="danger" onClick={() => api.cancelCompetition(compJob).catch((e) => setErr(errMsg(e)))}>Cancel comparison</Btn>}
        {compStatus?.status === "running" && <Banner kind="info">Comparison in progress — chat is paused until it finishes.</Banner>}
        {compStatus?.status === "error" && <Banner kind="error">{compStatus.error}</Banner>}
        {compResult && (
          <>
            <table className="tbl" style={{ marginTop: 10 }}>
              <thead><tr><th>Engine</th><th>Result</th><th>Decode (median)</th><th>Prefill (median)</th><th>First token (median)</th><th>Contexts</th></tr></thead>
              <tbody>
                {Object.entries(compResult.verdicts || {}).map(([b, v]: [string, any]) => (
                  <tr key={b}>
                    <td>{b}</td>
                    <td>{v.status === "valid" ? <span className="pill ok">MEASURED</span> : <span className="pill err">NO VALID RUN</span>}
                      {v.status !== "valid" && <span className="muted small"> {v.reason}</span>}</td>
                    <td>{v.decode_tps_median ? fmtNum(v.decode_tps_median, 1) : "—"}</td>
                    <td>{v.prefill_tps_median ? fmtNum(v.prefill_tps_median, 0) : "—"}</td>
                    <td>{v.ttft_ms_median ? fmtNum(v.ttft_ms_median, 0) : "—"}</td>
                    <td className="mono small">{(v.contexts_valid || []).map(fmtTokens).join(", ") || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">Engines may run different copies of a model (for example another quantization), so compare rows with that in mind; each row below names its file.</p>
            <details>
              <summary className="muted small">Per-test details ({compResult.rows?.length || 0})</summary>
              <table className="tbl">
                <thead><tr><th>Engine</th><th>Context</th><th>Prompt → reply</th><th>Decode</th><th>Prefill</th><th>VRAM peak</th><th>Outcome</th></tr></thead>
                <tbody>
                  {(compResult.rows || []).map((row: any, i: number) => (
                    <tr key={i}>
                      <td>{row.backend_id}</td>
                      <td>{fmtTokens(row.ctx)}</td>
                      <td className="mono small">{row.prompt_tokens ? `${row.prompt_tokens} → ${row.output_tokens}` : row.artifact || "—"}</td>
                      <td>{row.decode_tps ? fmtNum(row.decode_tps, 1) : "—"}</td>
                      <td>{row.prefill_tps ? fmtNum(row.prefill_tps, 0) : "—"}</td>
                      <td>{row.peak_vram_mib ? `${fmtNum(row.peak_vram_mib, 0)} MiB` : "—"}</td>
                      <td className="small">{row.error ? <span className="pill err">FAILED</span> : row.quality_ok === false ? <span className="pill err">FAILED CHECKS</span> : <span className="pill ok">measured</span>}
                        {row.error && <span className="muted"> {row.error.slice(0, 160)}</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </>
        )}
        {prepStage && <Banner kind="info">{prepStage}</Banner>}
        {prepInfo.map((p: any, i: number) => (
          <Row key={i} k={p.backend}>
            <StatusPill status={p.status} />
            <span className="muted small">{p.quantization_differs ? `uses the ${p.artifact_quant} copy of this model (this file is ${p.source_quant})` : (p.hint || p.reason || (p.status === "READY" ? "ready" : ""))}</span>
            {p.status === "NEEDS_DOWNLOAD" && p.recommended_repo && <Btn onClick={() => onNavigate({ details: p.recommended_repo })}>Get it from Find Models</Btn>}
            {p.status === "NEEDS_CONVERSION" && model && <Btn onClick={() => convertNow(model.id)} disabled={!!convertJob && !convertResult}>Convert a copy now</Btn>}
            {p.status === "NEEDS_CONVERSION" && p.convert_available === false && <span className="small">needs Python 3.11, which was not found</span>}
          </Row>
        ))}
        {convertResult && (
          <Banner kind={convertResult.status === "error" ? "error" : convertResult.status === "canceled" ? "warn" : "info"}>
            Conversion {convertResult.status}{convertResult.last_stage ? ` · ${convertResult.last_stage}` : ""}
            {convertResult.error ? ` — ${convertResult.error}` : ""}
            {convertResult.status === "done" ? " — the converted copy is now in My Models; select it there to optimize it with ninfer." : ""}
          </Banner>
        )}
        {convertJob && !convertResult && (
          <>
            <pre className="logs">{(convertStatus?.output_tail || []).slice(-8).join("\n") || "starting…"}</pre>
            <Btn kind="danger" onClick={() => api.convertCancel(convertJob).catch((e) => setErr(errMsg(e)))}>Cancel conversion</Btn>
          </>
        )}
      </details>

      <label><input type="checkbox" checked={allHistory} onChange={e => setAllHistory(e.target.checked)} />
        Show history for all models, including older runs without a model name</label>
      {history.length > 0 && (
        <details className="card" open={!running}>
          <summary className="muted small">Benchmark history ({history.length} run{history.length === 1 ? "" : "s"})</summary>
          <table className="tbl">
            <thead><tr><th>When</th>{allHistory && <th>Model</th>}<th>Goal</th><th>Outcome</th><th>Decode</th><th>Prefill</th><th>Configured context</th><th>Verified fill</th><th></th></tr></thead>
            <tbody>
              {history.map((r: any) => (
                <tr key={r.id}>
                  <td className="small">{(r.finished_at || r.started_at || "").replace("T", " ").slice(0, 16)}</td>
                  {allHistory && <td className="small">{r.model_label || "Unknown model"}</td>}
                  <td className="small">{OBJECTIVES.find((o) => o.key === r.objective)?.label || r.objective}</td>
                  <td><StatusPill status={r.status} />{r.reused && " · earlier measurement"}{r.recorded_requests > 0 && <small> · {r.recorded_requests} measured requests</small>}</td>
                  <td>{r.decode_tps ? fmtNum(r.decode_tps, 1) : "—"}</td>
                  <td>{r.prefill_tps ? fmtNum(r.prefill_tps, 0) : "—"}</td>
                  <td className="small">{r.effective_context ? fmtTokens(r.effective_context) : "—"}</td>
                  <td className="small">{r.minimum_tested_fill ? fmtTokens(r.minimum_tested_fill) : "—"}</td>
                  <td>
                    {r.winner_profile_id ? <Btn small onClick={() => onRestoreBest(r.winner_profile_id)}>Restore these settings</Btn> : null}
                    {r.error ? <span className="muted small" title={r.error}>{r.error.slice(0, 60)}</span> : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small" style={{ marginTop: 6 }}>
            Every run is recorded here, including the ones that found nothing, were canceled, or were interrupted.
            The verified winner is also on the model card in My Models.
          </p>
        </details>
      )}

      {status?.done && (events.length > 0) && (
        <details className="card"><summary className="muted small">Measurement log ({events.length} events)</summary>
          <pre className="logs">{events.map((e: any) => JSON.stringify(e)).join("\n")}</pre>
        </details>
      )}
    </div>
  );
}
