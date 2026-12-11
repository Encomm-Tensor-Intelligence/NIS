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

import { Activity, Boxes, ChartNoAxesCombined, ChevronDown, Compass, Cpu, Layers3, MessageSquare, SlidersHorizontal, Zap } from "lucide-react";
import { Machine } from "./Machine";

const icons = { optimize: Zap, discover: Compass, mymodels: Boxes, chat: MessageSquare,
  home: ChartNoAxesCombined, config: SlidersHorizontal, telemetry: Activity, diag: Cpu };
const SIMPLE = [
  { key: "optimize", label: "Auto Optimize", el: AutoOptimize },
  { key: "mymodels", label: "My Models", el: MyModels },
  { key: "discover", label: "Find Models", el: Discover },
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
  const [route, setRoute] = useState<Route>("optimize");
  const [selectedModel, setSelectedModel] = useState("");
  // Set when a screen asks to restore the saved best configuration into the manual settings.
  const [restoreRequest, setRestoreRequest] = useState<{ profileId: string; tick: number } | null>(null);
  const [runtime, setRuntime] = useState<any>(null);
  const [tel, setTel] = useState<any>(null);
  const [showAdvanced, setShowAdvanced] = useState(true);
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

  useEffect(() => { document.getElementById("main")?.scrollTo({ top: 0, behavior: "instant" }); }, [route]);
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-name"><Layers3 size={34} /><div>Nexus<small>Inference Studio</small></div></div>
        </div>
        <nav aria-label="Main">
          <div className="section-title">Workspace</div>
          {SIMPLE.map((s) => (
            <button key={s.key} className={route === s.key ? "nav-item active" : "nav-item"} aria-current={route === s.key ? "page" : undefined} onClick={() => setRoute(s.key)}>
              {React.createElement(icons[s.key])}{s.label}
            </button>
          ))}
          <button className="section-title" aria-expanded={showAdvanced} onClick={() => setShowAdvanced(!showAdvanced)}>
            Advanced <ChevronDown size={14} />
          </button>
          {ADVANCED.map((s) => (
            <button key={s.key} className={`nav-item ${route === s.key ? "active" : ""} ${showAdvanced ? "" : "collapsed"}`} aria-current={route === s.key ? "page" : undefined} onClick={() => setRoute(s.key)}>
              {React.createElement(icons[s.key])}{s.label}
            </button>
          ))}
        </nav>
        <Machine tel={tel} />
        <div className="sidebar-foot">
          <div className={`runtime-state st-${state}`} role="status">
            {offline ? "NIS is not responding"
              : state === "ready" ? `running ${runtime?.backend_id || ""} · ${runtime.port ? `port ${runtime.port}` : "ready"}`
              : owner ? `busy · ${owner.split(" ")[0]} in progress`
              : `model ${statePillText(state)}`}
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
