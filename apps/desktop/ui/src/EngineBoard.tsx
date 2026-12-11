import React from "react";
import { Activity, Cpu, Check, Layers, Trophy } from "lucide-react";
import { fmtNum } from "./api";

type Reading = { decode_tps?: number; prefill_tps?: number; ttft_ms?: number; backend_build?: string; finished_at?: string };
type Engine = {engine_id: string; name: string; available: boolean; component?:string; compat?:string; verified?: Reading; version?: string; reason?: string};
type Sample = Reading & {engine: string; score?: number; ok?: boolean; reason?: string};

export function EngineBoard({engines, running, events, results, winner, active, reference}: {
  reference?: Reading & {engine: string};
  engines: Engine[]; running: boolean; events: Sample[]; results: Sample[]; winner?: string; active: string;
}) {
  const live = running || results.length > 0;
  const rows = engines.filter(e => !live || active === "auto" || active === e.engine_id).map(e => {
    const sample = running ? events.filter(v => v.engine === e.engine_id && v.score != null).slice(-1)[0]
      : results.find(r => r.engine === e.engine_id);
    const data = live ? sample : e.verified;
    const mismatch = data?.backend_build && e.version && data.backend_build !== e.version;
    const note = !e.available ? e.reason : sample?.reason || (running ? data ? "Latest valid trial" : "Awaiting measurement"
      : live ? sample?.ok ? "Verified" : "No verified result"
      : data ? [data.finished_at?.slice(0,10), mismatch && "Older build"].filter(Boolean).join(" · ") : "Ready to benchmark");
    return { ...e, data, note };
  });
  return <section className="card board" aria-live="polite">
    <h2><Activity/> Engine performance <small>{running ? "Live trials" : live ? "Results" : "History"}</small></h2>
    {!rows.length && <p className="muted">Select a local model to check engine compatibility.</p>}
    {rows.filter(e=>e.available).map(({engine_id, name, data, note, available, component, compat, reason}) =>
      <div key={engine_id} className="engine-record">
        <div className="engine-name">
          <span className="icon-tile">{engine_id === "strata" ? <Layers/> : <Cpu/>}</span>
          <div><b>{name}</b><small title={reason}>{component ? component+" · " : ""}{note}</small></div>
          {winner === engine_id ? <strong><Trophy/> Winner</strong> : available && !live && <strong title={reason}><Check/> {compat==="UNKNOWN" ? "Needs test" : "Compatible"}</strong>}
        </div>
        {available && (["decode_tps","prefill_tps"] as const).map(key => {
          const value = data?.[key];
          const max = Math.max(0,...rows.map(r => r.data?.[key] ?? 0));
          return <div key={key} className={"rate "+key}>
            {key === "decode_tps" ? "Decode" : "Prefill"}
            <div className="meter">{value != null && max > 0 && <i style={{width: 100*value/max+"%"}}/>}</div>
            <b>{value == null ? "—" : fmtNum(value,1)} <small>tok/s</small></b>
          </div>;
        })}
      </div>)}
    {reference && <div className="personal">
      <b>Your reference · {reference.engine}</b><small>User reported</small>
      <div>Decode <strong>{reference.decode_tps} tok/s</strong> · Prefill <strong>{reference.prefill_tps} tok/s</strong></div>
    </div>}
    {rows.some(e=>!e.available) && <div className="unsupported">
      <b>Excluded from this benchmark</b>
      {rows.filter(e=>!e.available).map(e=><div key={e.engine_id}><strong>{e.name}</strong> · {e.reason}</div>)}
    </div>}
    <p className="caption">{running ? "Trial speeds are provisional until verification finishes." : live ?
      "Each bar compares the same metric across engines." : rows.some(e=>e.data) ? "Previous measurements may use different settings. Run a benchmark for a matched comparison." : "Only verified NIS results count toward the winner."}</p>
  </section>;
}
