import React, { useEffect, useState } from "react";
import { api } from "./api";
import { Banner, Btn, Row } from "./components";

const POLICIES = ["manual", "notify", "automatic"];

export function InferenceEnginesPanel({ backends, onErr }: { backends: any[]; onErr: (msg: string) => void }) {
  const [engines, setEngines] = useState<any[]>([]);
  const [policy, setPolicyState] = useState<Record<string, string>>({});
  const [strataInstalling, setStrataInstalling] = useState(false);
  const [updateInfo, setUpdateInfo] = useState<any>(null);

  useEffect(() => {
    api.engineManager().then((r: any) => {
      setEngines(r.engines || []);
      // The saved policies come with the engine cards: the selector shows what is in force.
      const saved: Record<string, string> = {};
      for (const e of r.engines || []) saved[e.engine_id] = e.update_policy || "manual";
      setPolicyState((p) => ({ ...saved, ...p }));
    }).catch((e: any) => onErr(e.message || "fetch failed"));
    // The periodic scheduler records its checks here; show the latest one.
    api.updateNotifications().then(setLastCheck).catch(() => { /* no check yet */ });
  }, []);

  const [lastCheck, setLastCheck] = useState<any>(null);

  const setPol = async (engineId: string | null, pol: string) => {
    try {
      await api.setUpdatePolicy(engineId, pol);
      setPolicyState((p) => ({ ...p, [engineId || "global"]: pol }));
    } catch (e: any) { onErr(e.message || "policy update failed"); }
  };

  const installStrata = async () => {
    setStrataInstalling(true);
    try {
      await api.installStrata();
      setEngines((prev: any[]) => prev.map((e: any) =>
        e.engine_id === "strata" ? { ...e, installed: true } : e));
    } catch (e: any) { onErr(e.message || "Strata install failed"); }
    finally { setStrataInstalling(false); }
  };

  const checkUpdates = async () => {
    try {
      const r = await api.strataUpdateCheck();
      setUpdateInfo(r);
    } catch (e: any) { onErr(e.message || "update check failed"); }
  };

  return (
    <div className="card">
      <h2>Inference Engines <span className="muted h-sub">installed engines and their status</span></h2>
      {engines.map((e: any) => (
        <div key={e.engine_id} style={{ marginBottom: 12, padding: 8, border: "1px solid #30363d", borderRadius: 6 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <b>{e.name}</b>
            <span className={`pill ${e.installed ? "ok" : "muted"}`}>{e.installed ? "Installed" : "Not installed"}</span>
            {e.active && <span className="pill ok">Active</span>}
            {e.profiles_count > 0 && <span className="muted small">{e.profiles_count} profile(s)</span>}
          </div>
          {(e.notes || []).map((n: string, i: number) => <div key={i} className="muted small">{n}</div>)}
          {e.engine_id === "strata" && (
            <div style={{ marginTop: 6 }}>
              {!e.installed && (
                <Btn small kind="primary" onClick={installStrata} disabled={strataInstalling}>
                  {strataInstalling ? "Installing…" : "Install Strata Terminal"}
                </Btn>
              )}
              {e.installed && (
                <Btn small onClick={checkUpdates} ariaLabel="Check for Strata updates">Check for updates</Btn>
              )}
              <div style={{ marginTop: 6 }}>
                <span className="muted small">Update policy: </span>
                <select value={policy[e.engine_id] || "manual"} onChange={(ev) => setPol(e.engine_id, ev.target.value)}
                        aria-label={`Update policy for ${e.name}`} style={{ width: 120 }}>
                  {POLICIES.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
              </div>
              {updateInfo && updateInfo.update_available && (
                <Banner kind="info">Update available: {updateInfo.latest_tag}</Banner>
              )}
            </div>
          )}
          {e.engine_id === "llama.cpp-pinned" && e.path && (
            <div className="muted small" style={{ marginTop: 4 }}>Path: {e.path}</div>
          )}
        </div>
      ))}
      <div style={{ marginTop: 8 }}>
        <span className="muted small">Global update policy: </span>
        <select value={policy["global"] || "manual"} onChange={(ev) => setPol(null, ev.target.value)}
                aria-label="Global update policy" style={{ width: 120 }}>
          {POLICIES.map((p) => <option key={p} value={p}>{p}</option>)}
        </select>
        <span style={{ marginLeft: 8 }} />
        <Btn small onClick={async () => {
          try {
            await api.runUpdateCheck();
            setLastCheck(await api.updateNotifications());
          } catch (e: any) { onErr(e.message || "update check failed"); }
        }}>Check all engines now</Btn>
        <span className="muted small" style={{ marginLeft: 8 }}>
          notify/automatic engines are re-checked every 30 minutes while NIS runs; checking never starts a model.
        </span>
      </div>
      {lastCheck && (
        <div className="muted small" style={{ marginTop: 6 }}>
          Last check: {(lastCheck.checked_at || "").replace("T", " ").slice(0, 16) || "never"}
          {lastCheck.deferred_busy ? " · deferred (an engine was busy)" : ""}
          {(lastCheck.results || []).filter((r: any) => r.action !== "none").map((r: any) => (
            <div key={r.engine_id}>
              {r.engine_id}: {r.action}{r.update_available ? ` — update available${r.latest_tag ? ` (${r.latest_tag})` : ""}` : ""}
              {r.action === "deferred" ? " — will retry when the engine is idle" : ""}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
