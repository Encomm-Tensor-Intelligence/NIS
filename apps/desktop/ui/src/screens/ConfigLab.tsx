import React, { useEffect, useMemo, useRef, useState } from "react";
import { api, fmtNum } from "../api";
import { Banner, Btn, Prediction, Row, StatusPill } from "../components";

const CTX_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];

export function ConfigLab({ runtime }: any) {
  const [models, setModels] = useState<any[]>([]);
  const [artifactId, setArtifactId] = useState<string>("");
  const [backends, setBackends] = useState<any[]>([]);
  const [backendId, setBackendId] = useState("llama.cpp");
  // pending (what-if) config — never auto-applied
  const [ctx, setCtx] = useState(8192);
  const [promptTokens, setPromptTokens] = useState(1024);
  const [outputTokens, setOutputTokens] = useState(512);
  const [kvK, setKvK] = useState("auto");
  const [kvV, setKvV] = useState("auto");
  const [gpuLayers, setGpuLayers] = useState(999);
  const [moeCache, setMoeCache] = useState(0);
  const [cpuMoe, setCpuMoe] = useState(false);
  const [cpuShare, setCpuShare] = useState(0.0);
  const [fa, setFa] = useState("auto");
  const [threads, setThreads] = useState<number | null>(null);
  const [batch, setBatch] = useState<number | null>(null);
  const [profile, setProfile] = useState<any>(null);
  const [est, setEst] = useState<any>(null);
  const [estErr, setEstErr] = useState<string | null>(null);
  const [applying, setApplying] = useState(false);
  const [applyMsg, setApplyMsg] = useState<string | null>(null);
  const [benchMsg, setBenchMsg] = useState<string | null>(null);
  const [autoMsg, setAutoMsg] = useState<{ kind: "info" | "warn" | "error"; text: string } | null>(null);
  const debounce = useRef<any>(null);

  useEffect(() => {
    api.localModels().then((ms) => {
      setModels(ms);
      if (ms.length && !artifactId) setArtifactId(ms[0].id);
    }).catch(() => {});
    api.backends().then((bs: any[]) => {
      setBackends(bs);
      const ready = bs.find((b) => b.present && b.status === "READY");
      if (ready) setBackendId(ready.backend_id);
    }).catch(() => {});
  }, []);

  // track the saved optimized profile for the selected model (Restore Best + diff display)
  useEffect(() => {
    if (!artifactId) { setProfile(null); return; }
    api.localModels().then((ms: any[]) => {
      const m = ms.find((x) => x.id === artifactId);
      setProfile(m?.profile || null);
    }).catch(() => {});
  }, [artifactId]);

  const settings = useMemo(() => ({
    kv_k: kvK, kv_v: kvV, cpu_moe: cpuMoe, expert_cache_mib: moeCache,
    moe_cache_cpu_share: cpuShare, gpu_layers: gpuLayers, flash_attn: fa,
  }), [kvK, kvV, cpuMoe, moeCache, cpuShare, gpuLayers, fa]);

  // Immediate local recomputation of the memory plan happens server-side (<250ms
  // target): metadata read is cached by the OS; no model load, no benchmark.
  useEffect(() => {
    if (!artifactId) return;
    clearTimeout(debounce.current);
    debounce.current = setTimeout(async () => {
      setEstErr(null);
      try {
        setEst(await api.estimate({
          artifact_id: artifactId,
          backend_id: backendId,
          context_capacity_tokens: ctx,
          planned_prompt_tokens: promptTokens,
          planned_output_tokens: outputTokens,
          settings,
        }));
      } catch (e: any) { setEstErr(e.message); }
    }, 60); // debounce only for fast slider events; target <250ms response
    return () => clearTimeout(debounce.current);
  }, [artifactId, ctx, promptTokens, outputTokens, settings]);

  const applied = runtime?.applied_config;
  const differs = !applied || applied.context_tokens !== ctx || applied.kv_k !== kvK ||
    applied.kv_v !== kvV || applied.cpu_moe !== cpuMoe || applied.moe_cache_mib !== moeCache ||
    applied.flash_attn !== fa;

  const apply = async () => {
    setApplying(true); setApplyMsg(null);
    try {
      await api.runtimeStop();
      const res = await api.runtimeStart({
        artifact_id: artifactId, backend_id: backendId, context_tokens: ctx, kv_k: kvK, kv_v: kvV,
        gpu_layers: gpuLayers === 999 ? 999 : gpuLayers, flash_attn: fa,
        cpu_moe: cpuMoe, moe_cache_mib: moeCache,
        moe_cache_cpu_share: cpuShare,
        ...(threads ? { threads } : {}), ...(batch ? { batch } : {}),
      });
      setApplyMsg(res.ok ? `Applied & restarted on port ${res.port} (${backendId})` : `Failed: ${res.problems?.join("; ")}`);
    } catch (e: any) { setApplyMsg(`Failed: ${e.message}`); }
    finally { setApplying(false); }
  };

  const restoreBest = async () => {
    if (!profile) return;
    try {
      const cfg = JSON.parse(profile.config_json || "{}");
      setCtx(profile.tested_ctx || cfg.context_tokens || 4096);
      setCpuMoe(!!cfg.cpu_moe); setMoeCache(cfg.moe_cache_mib || 0);
      setCpuShare(cfg.moe_cache_cpu_share || 0);
      setGpuLayers(cfg.gpu_layers ?? 999);
      setKvK(cfg.kv_k || "auto"); setKvV(cfg.kv_v || "auto");
      setFa(cfg.flash_attn || "auto");
      setBackendId(profile.backend_id || "llama.cpp");
      setAutoMsg({ kind: "info", text: `Restored the saved optimized configuration (measured decode ${fmtNum(profile.decode_tps, 1)} tok/s). Click Apply & Restart to run it.` });
    } catch (e: any) { setAutoMsg({ kind: "error", text: e.message }); }
  };

  const autoSelectBackend = async () => {
    try {
      const rows = await api.benchmarks(artifactId);
      const valid = (rows as any[]).filter((r) => !r.error && r.quality_ok && r.decode_tps);
      if (!valid.length) { setAutoMsg({ kind: "warn", text: "No valid measured benchmarks for this model yet — run Benchmark this config first." }); return; }
      const byBackend: Record<string, number[]> = {};
      for (const r of valid) { (byBackend[r.backend_id] ||= []).push(r.decode_tps); }
      const best = Object.entries(byBackend)
        .map(([b, v]) => ({ b, med: v.slice().sort()[Math.floor(v.length / 2)] }))
        .sort((x, y) => y.med - x.med)[0];
      setBackendId(best.b);
      setAutoMsg({ kind: "info", text: `Selected ${best.b} — fastest MEASURED median decode (${fmtNum(best.med, 1)} t/s across ${byBackend[best.b].length} runs).` });
    } catch (e: any) { setAutoMsg({ kind: "error", text: e.message }); }
  };

  const runCalibration = async () => {
    setBenchMsg("running benchmark (loads model)…");
    try {
      const { benchmark_id } = await api.startBenchmark({
        artifact_id: artifactId, backend_id: backendId, context_tokens: ctx, repeats: 2,
        workloads: [
          { prompt_tokens: 1024, output_tokens: 256 },
          { prompt_tokens: Math.min(4096, Math.floor(ctx / 2)), output_tokens: 128 },
        ],
      });
      const poll = setInterval(async () => {
        const st = await api.benchmarkStatus(benchmark_id);
        if (st.status === "done") {
          clearInterval(poll);
          const rows = (st.results || []).filter((r: any) => !r.error);
          setBenchMsg(rows.length
            ? `Measured: ${rows.map((r: any) => `${r.prompt_tokens}→ decode ${fmtNum(r.decode_tps, 0)} t/s, prefill ${fmtNum(r.prefill_tps, 0)} t/s`).join(" · ")}`
            : `Benchmark failed: ${JSON.stringify(st.results?.[0]?.error || "?").slice(0, 160)}`);
        } else if (st.status === "error") {
          clearInterval(poll);
          setBenchMsg(`Benchmark error: ${st.error}`);
        }
      }, 2000);
    } catch (e: any) { setBenchMsg(`Error: ${e.message}`); }
  };

  const preds = est?.predictions || {};
  const ranges = est?.ranges || {};
  const plan = est?.memory_plan;
  const provOf = (k: string) => ranges?.[k]?.provenance || (est?.provenance === "calibrated" ? "measured" : null);
  // difference vs the saved optimized profile, shown honestly: estimates carry a
  // "?" inherently; deltas vs MEASURED baselines are exact arithmetic on real numbers
  const diffSuffix = (estVal: number | null | undefined, measured: number | null | undefined, higherBetter: boolean) => {
    if (!estVal || !measured) return "";
    const pct = ((estVal - measured) / measured) * 100;
    const better = higherBetter ? pct > 2 : pct < -2;
    const worse = higherBetter ? pct < -2 : pct > 2;
    const arrow = better ? " ▲" : worse ? " ▼" : " ≈";
    return ` (vs optimized ${pct >= 0 ? "+" : ""}${pct.toFixed(0)}%${arrow})`;
  };

  return (
    <div className="screen">
      <h1>Configuration Lab <span className="muted h-sub">pending preview vs applied</span></h1>
      {estErr && <Banner kind="error">{estErr}</Banner>}
      {!models.length && <Banner kind="warn">No local models yet — download one in Discover first.</Banner>}

      <div className="cols">
        <div className="card">
          <h2>Pending configuration <span className="muted h-sub">(preview — nothing applied until you click)</span></h2>
          <Row k="Model">
            <select value={artifactId} onChange={(e) => setArtifactId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.file_name}{m.is_moe ? " · MoE" : ""}</option>)}
            </select>
          </Row>
          <Row k="Backend">
            <select value={backendId} onChange={(e) => setBackendId(e.target.value)}>
              {backends.filter((b) => b.present).map((b) => (
                <option key={b.backend_id} value={b.backend_id} disabled={b.status !== "READY"}>
                  {b.backend_id}{b.status !== "READY" ? ` (${b.status})` : b.version ? ` ${b.version}` : ""}
                </option>
              ))}
            </select>
            <span className="muted small">{backends.find((b) => b.backend_id === backendId)?.notes?.[0]}</span>
          </Row>
          <Row k="Context capacity">
            <select value={ctx} onChange={(e) => setCtx(+e.target.value)}>
              {CTX_CHOICES.map((c) => <option key={c} value={c}>{(c / 1024).toFixed(0)}K</option>)}
            </select>
          </Row>
          <Row k={`Prompt tokens to prefill`}>
            <input type="range" min={128} max={Math.max(ctx - 512, 128)} step={128} value={promptTokens}
                   onChange={(e) => setPromptTokens(+e.target.value)} />
            <b>&nbsp;{fmtNum(promptTokens, 0)}</b>
            <span className="muted">&nbsp;· capacity ≠ prefill — they are separate controls</span>
          </Row>
          <Row k="Output tokens">
            <input type="range" min={64} max={2048} step={64} value={outputTokens}
                   onChange={(e) => setOutputTokens(+e.target.value)} />
            <b>&nbsp;{fmtNum(outputTokens, 0)}</b>
          </Row>
          <Row k="KV dtype K/V">
            <select value={kvK} onChange={(e) => setKvK(e.target.value)}>
              {["auto", "f16", "q8_0", "q4_0"].map((v) => <option key={v}>{v}</option>)}
            </select>
            <select value={kvV} onChange={(e) => setKvV(e.target.value)}>
              {["auto", "f16", "q8_0", "q4_0"].map((v) => <option key={v}>{v}</option>)}
            </select>
          </Row>
          <Row k="Flash attention">
            <select value={fa} onChange={(e) => setFa(e.target.value)}>
              {["auto", "on", "off"].map((v) => <option key={v}>{v}</option>)}
            </select>
          </Row>
          <Row k="GPU layers">
            <input type="range" min={0} max={999} step={1} value={gpuLayers} onChange={(e) => setGpuLayers(+e.target.value)} />
            <b>&nbsp;{gpuLayers >= 999 ? "max" : gpuLayers}</b>
          </Row>
          <Row k="MoE experts on CPU">
            <input type="checkbox" checked={cpuMoe} onChange={(e) => setCpuMoe(e.target.checked)} />
            <span className="muted">&nbsp;--cpu-moe (llama.cpp verified flag)</span>
          </Row>
          <Row k="Expert hot-cache (MiB)">
            <input type="range" min={0} max={4096} step={64} value={moeCache}
                   onChange={(e) => setMoeCache(+e.target.value)} disabled={!cpuMoe && !moeCache} />
            <b>&nbsp;{fmtNum(moeCache, 0)} MiB</b>
          </Row>
          <Row k="CPU share of cache misses">
            <input type="range" min={0} max={1} step={0.05} value={cpuShare}
                   onChange={(e) => setCpuShare(+e.target.value)} disabled={!moeCache} />
            <b>&nbsp;{(cpuShare * 100).toFixed(0)}%</b>
          </Row>
          <Row k="CPU threads">
            <input type="number" min={1} max={64} value={threads ?? ""} placeholder="auto"
                   onChange={(e) => setThreads(e.target.value ? +e.target.value : null)} />
            <span className="muted small">&nbsp;physical-core count is usually fastest</span>
          </Row>
          <Row k="Batch size">
            <input type="number" min={1} max={8192} step={16} value={batch ?? ""} placeholder="backend default"
                   onChange={(e) => setBatch(e.target.value ? +e.target.value : null)} />
          </Row>
          <div style={{ marginTop: 14, display: "flex", gap: 8, flexWrap: "wrap" }}>
            <Btn kind="primary" onClick={apply} disabled={applying || !artifactId}>
              {applying ? "Restarting…" : differs ? "Apply & Restart" : "Applied ✓"}
            </Btn>
            <Btn onClick={runCalibration} disabled={!artifactId}>Benchmark this config</Btn>
            <Btn onClick={autoSelectBackend} disabled={!artifactId} title="pick the fastest MEASURED backend for this model from benchmark history">Auto select fastest backend</Btn>
            {profile && (
              <Btn onClick={restoreBest} title="reload the saved fastest-verified configuration">⟲ Restore Best Settings</Btn>
            )}
          </div>
          {autoMsg && <Banner kind={autoMsg.kind}>{autoMsg.text}</Banner>}
          {applyMsg && <Banner kind={applyMsg.startsWith("Applied") ? "info" : "error"}>{applyMsg}</Banner>}
          {benchMsg && <Banner kind="info">{benchMsg}</Banner>}
        </div>

        <div className="card">
          <h2>What-if prediction <span className="muted h-sub">updates as sliders move; provenance shown per number</span></h2>
          <div className="preds">
            <Prediction label={"Decode TPS" + diffSuffix(preds.decode_tps, profile?.decode_tps, true)}
                        value={preds.decode_tps} provenance={provOf("decode_tps")}
                        unit="tok/s" range={ranges?.decode_tps?.observed} />
            <Prediction label={"Prefill TPS" + diffSuffix(preds.prefill_tps, profile?.prefill_tps, true)}
                        value={preds.prefill_tps} provenance={provOf("prefill_tps")}
                        unit="tok/s" range={ranges?.prefill_tps?.observed} />
            <Prediction label={"TTFT" + diffSuffix(preds.ttft_seconds ? preds.ttft_seconds * 1000 : null, profile?.ttft_ms, false)}
                        value={preds.ttft_seconds ? preds.ttft_seconds * 1000 : null}
                        provenance={provOf("ttft_ms")} unit="ms" range={ranges?.ttft_ms?.observed} />
            <Prediction label="Prefill time" value={preds.prefill_time_seconds} provenance={est?.provenance === "calibrated" ? "interpolated-from-measured" : null} unit="s" />
            <Prediction label="Peak VRAM (predicted)" value={null} provenance={plan ? "heuristic-plan" : null} unit="MiB" />
            <Prediction label="Peak RAM (predicted)" value={null} provenance={null} unit="MiB" />
          </div>
          {profile?.decode_tps ? (
            <div className="muted small" style={{ marginBottom: 10 }}>
              vs saved optimized: decode {fmtNum(profile.decode_tps, 1)} tok/s · prefill {fmtNum(profile.prefill_tps, 0)} ·
              TTFT {fmtNum(profile.ttft_ms, 0)} ms — estimates shown above are compared against these MEASURED numbers
              (label suffix shows the difference).
            </div>
          ) : null}
          <div className="card inset">
            <h3>Memory plan (from real tensor metadata + hardware scan)</h3>
            {plan ? (
              <>
                <Row k="Feasibility"><StatusPill status={plan.feasibility} /></Row>
                <Row k="Weights (non-expert, VRAM)">{fmtNum(plan.components?.weights_non_expert_vram_mib, 0)} MiB <span className="muted">est. from tensor info</span></Row>
                {plan.components?.weights_expert_vram_mib ? <Row k="Weights (experts, VRAM)">{fmtNum(plan.components.weights_expert_vram_mib, 0)} MiB</Row> : null}
                {plan.components?.weights_expert_ram_mib ? <Row k="Experts on CPU">{fmtNum(plan.components.weights_expert_ram_mib, 0)} MiB host RAM</Row> : null}
                <Row k="KV @ capacity ({ctx} tok)">{fmtNum(plan.components?.kv_vram_mib_at_capacity, 0)} MiB
                  <span className="muted"> {plan.kv_provenance}</span></Row>
                <Row k="Compute buffers">{fmtNum(plan.components?.compute_buffers_mib_heuristic, 0)} MiB <span className="muted">heuristic, loader overrides</span></Row>
                <Row k="Safety reserve">{fmtNum(plan.components?.vram_reserve_mib, 0)} MiB (WDDM desktop)</Row>
                <Row k="Total vs dedicated">{fmtNum(plan.components?.vram_total_with_reserve_mib, 0)} / {fmtNum(est?.hardware_free_vram_mib != null ? plan.headroom_mib + plan.components?.vram_total_with_reserve_mib : null, 0)} MiB</Row>
                <Row k="Headroom">{fmtNum(plan.headroom_mib, 0)} MiB</Row>
              </>
            ) : <p className="muted">No plan — scan hardware and select a model.</p>}
          </div>
          {est?.warnings?.length > 0 && (
            <Banner kind="warn">{est.warnings.map((w: string, i: number) => <div key={i}>⚠ {w}</div>)}</Banner>
          )}
          {est?.placement_recommendation?.recommendation && (
            <div className="card inset">
              <h3>Hybrid placement recommendation (Phase D)</h3>
              <Row k="Recommended config">
                <code className="mono small">{JSON.stringify(est.placement_recommendation.recommendation.config)}</code>
              </Row>
              <Row k="Feasibility at recommended"><StatusPill status="FITS_PREDICTED" /></Row>
              <Row k="VRAM at recommended">{fmtNum(est.placement_recommendation.recommendation.plan?.components?.vram_total_with_reserve_mib, 0)} MiB</Row>
              <Row k="Provenance"><span className="muted">{est.placement_recommendation.recommendation.provenance}</span></Row>
              <Btn onClick={() => {
                const c = est.placement_recommendation.recommendation.config;
                setCtx(c.context_tokens); setCpuMoe(!!c.cpu_moe);
                setMoeCache(c.moe_cache_mib || 0);
                setGpuLayers(c.gpu_layers ?? 999);
                setKvK(c.kv_k || "auto"); setKvV(c.kv_v || "auto");
              }}>Load into pending preview</Btn>
            </div>
          )}
          {est?.can_run === null && (
            <Banner kind="info">Feasibility unknown (no hardware scan or no metadata). No numbers are invented.</Banner>
          )}
        </div>
      </div>

      <div className="card">
        <h2>Applied vs pending</h2>
        <Row k="Applied state"><StatusPill status={runtime?.state} /></Row>
        {differs
          ? <Banner kind="warn">Pending settings differ from the running model. llama.cpp requires unload/restart —
              clicking Apply &amp; Restart will stop the active model (chat state is lost). Nothing changes silently.</Banner>
          : <Banner kind="info">Pending configuration matches the running model.</Banner>}
        {applied && (
          <table className="tbl">
            <thead><tr><th>Key</th><th>Applied</th><th>Pending</th></tr></thead>
            <tbody>
              {[["context_tokens", ctx], ["kv_k", kvK], ["kv_v", kvV], ["flash_attn", fa],
                ["cpu_moe", String(cpuMoe)], ["moe_cache_mib", moeCache]].map(([k, v]) => (
                <tr key={String(k)}>
                  <td>{String(k)}</td>
                  <td className="mono">{String(applied[k])}</td>
                  <td className={`mono ${String(applied[k]) !== String(v) ? "diff" : ""}`}>{String(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
