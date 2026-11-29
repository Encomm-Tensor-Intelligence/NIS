import React, { useEffect, useState } from "react";
import { api, openEventsWs, usePoll } from "./api";
import { Banner, ErrorBoundary } from "./components";
import { Home } from "./screens/Home";
import { Discover } from "./screens/Discover";
import { MyModels } from "./screens/MyModels";
import { ModelDetails } from "./screens/ModelDetails";
import { ConfigLab } from "./screens/ConfigLab";
import { LiveTelemetry } from "./screens/LiveTelemetry";
import { AutoOptimize } from "./screens/AutoOptimize";
import { ChatApi } from "./screens/ChatApi";
import { Diagnostics } from "./screens/Diagnostics";

const SIMPLE = [
  { key: "discover", label: "Find Models", el: Discover },
  { key: "mymodels", label: "My Models", el: MyModels },
  { key: "optimize", label: "Auto Optimize", el: AutoOptimize },
  { key: "chat", label: "Run / Chat", el: ChatApi },
  { key: "home", label: "Dashboard", el: Home },
] as const;

const ADVANCED = [
  { key: "config", label: "Advanced Settings", el: ConfigLab },
  { key: "telemetry", label: "Live Telemetry", el: LiveTelemetry },
  { key: "diag", label: "Engines & Diagnostics", el: Diagnostics },
] as const;

const SCREENS = [...SIMPLE, ...ADVANCED] as const;

export type Route = (typeof SCREENS)[number]["key"] | { details: string };

export function App() {
  const [route, setRoute] = useState<Route>("discover");
  const [selectedModel, setSelectedModel] = useState("");
  // Set when a screen asks to restore the saved best configuration into the manual settings.
  const [restoreRequest, setRestoreRequest] = useState<{ profileId: string; tick: number } | null>(null);
  const [runtime, setRuntime] = useState<any>(null);
  const [tel, setTel] = useState<any>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [offline, setOffline] = useState(false);
  // A notice set by whoever started NIS (for example a test instance), shown on every screen.
  const banner = usePoll<any>(() => api.health(), 30000)?.banner ?? null;

  useEffect(() => {
    let alive = true, inFlight = false;
    const tick = async () => {
      if (!alive || inFlight) return;
      inFlight = true;
      try { const r = await api.runtimeStatus(); if (alive) { setRuntime(r); setOffline(false); } }
      catch { if (alive) setOffline(true); }
      finally { inFlight = false; }
    };
    tick();
    const id = setInterval(tick, 2000);
    const ws = openEventsWs((d) => { if (d?.type === "telemetry") setTel(d); });
    return () => { alive = false; clearInterval(id); ws.close(); };
  }, []);

  const state = runtime?.state || "idle";
  const owner: string | null = runtime?.blocked_by ?? null;

  const navigate = (r: Route, modelId?: string) => {
    if (modelId) setSelectedModel(modelId);
    setRoute(r);
  };
  const restoreBest = (profileId: string) => {
    setRestoreRequest({ profileId, tick: Date.now() });
    setShowAdvanced(true);
    setRoute("config");
  };

  const shared = { selectedModel, onNavigate: navigate, onRestoreBest: restoreBest, tel, runtime };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-name">NEXUS Inference Studio</div>
          <div className={`runtime-state st-${state}`} role="status">
            {offline ? "NIS is not responding"
              : state === "ready" ? `running ${runtime?.backend_id || ""} · ${runtime.port ? `port ${runtime.port}` : "ready"}`
              : owner ? `busy · ${owner.split(" ")[0]} in progress`
              : `model ${statePillText(state)}`}
          </div>
        </div>
        <nav aria-label="Main">
          {SIMPLE.map((s) => (
            <button key={s.key} className={route === s.key ? "nav-item active" : "nav-item"} aria-current={route === s.key ? "page" : undefined} onClick={() => setRoute(s.key)}>
              {s.label}
            </button>
          ))}
          <button className="nav-item nav-toggle" aria-expanded={showAdvanced} onClick={() => setShowAdvanced(!showAdvanced)}>
            {showAdvanced ? "▾" : "▸"} Advanced
          </button>
          {showAdvanced && ADVANCED.map((s) => (
            <button key={s.key} className={route === s.key ? "nav-item active nav-adv" : "nav-item nav-adv"} aria-current={route === s.key ? "page" : undefined} onClick={() => setRoute(s.key)}>
              {s.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div title={offline ? undefined : `NIS control service: http://127.0.0.1:${location.port} (OpenAI-compatible API at /v1)`}>
            local-first · no account<br />runs on this computer
          </div>
          <div>
            GPU {tel?.signals?.gpu_util?.value != null ? `${tel.signals.gpu_util.value.toFixed(0)}%`
              : tel ? "sensor unavailable" : "…"}
          </div>
        </div>
      </aside>
      <main className="content" id="main">
        {banner && <Banner kind="warn"><b>{banner}</b></Banner>}
        <ErrorBoundary onReset={() => setRoute("discover")}>
          {typeof route === "object" && "details" in route ? (
            <ModelDetails repoId={route.details} goBack={() => setRoute("discover")} onNavigate={navigate} />
          ) : (
            (() => {
              const s = SCREENS.find((x) => x.key === route)!;
              const El = s.el;
              return <El {...shared} restoreRequest={restoreRequest} onRestored={() => setRestoreRequest(null)} />;
            })()
          )}
        </ErrorBoundary>
      </main>
    </div>
  );
}

function statePillText(state: string): string {
  const map: Record<string, string> = { idle: "not running", loading: "loading", starting: "starting", error: "error", stopping: "stopping" };
  return map[state] || state;
}
