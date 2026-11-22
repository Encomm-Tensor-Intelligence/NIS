import React, { useEffect, useState } from "react";
import { api, openEventsWs } from "./api";
import { Home } from "./screens/Home";
import { Discover } from "./screens/Discover";
import { ModelDetails } from "./screens/ModelDetails";
import { ConfigLab } from "./screens/ConfigLab";
import { LiveTelemetry } from "./screens/LiveTelemetry";
import { AutoOptimize } from "./screens/AutoOptimize";
import { ChatApi } from "./screens/ChatApi";
import { Diagnostics } from "./screens/Diagnostics";

const SCREENS = [
  { key: "home", label: "Home", el: Home },
  { key: "discover", label: "Discover Models", el: Discover },
  { key: "config", label: "Configuration Lab", el: ConfigLab },
  { key: "telemetry", label: "Live Telemetry", el: LiveTelemetry },
  { key: "optimize", label: "Auto Optimize", el: AutoOptimize },
  { key: "chat", label: "Chat & API", el: ChatApi },
  { key: "diag", label: "Diagnostics", el: Diagnostics },
] as const;

export type Route = (typeof SCREENS)[number]["key"] | { details: string };

export function App() {
  const [route, setRoute] = useState<Route>("home");
  const [runtime, setRuntime] = useState<any>(null);
  const [tel, setTel] = useState<any>(null);

  useEffect(() => {
    let alive = true;
    const tick = setInterval(async () => {
      if (!alive) return;
      try { setRuntime(await api.runtimeStatus()); } catch { /* offline */ }
    }, 2000);
    const ws = openEventsWs((d) => {
      if (d?.type === "telemetry") setTel(d);
    });
    return () => { alive = false; clearInterval(tick); ws.close(); };
  }, []);

  const state = runtime?.state || "idle";

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-name">NEXUS Inference Studio</div>
          <div className={`runtime-state st-${state}`}>
            runtime: {state}{runtime?.port ? ` · :${runtime.port}` : ""}
          </div>
        </div>
        <nav>
          {SCREENS.map((s) => (
            <button
              key={s.key}
              className={route === s.key ? "nav-item active" : "nav-item"}
              onClick={() => setRoute(s.key)}
            >
              {s.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div>backend llama.cpp b12631 · CUDA 13.5</div>
          <div>telemetry {tel?.signals?.gpu_util?.value != null ? `${tel.signals.gpu_util.value.toFixed(0)}% GPU` : "connecting…"}</div>
        </div>
      </aside>
      <main className="content">
        {typeof route === "object" && "details" in route ? (
          <ModelDetails repoId={route.details} goBack={() => setRoute("discover")} onNavigate={(r: Route) => setRoute(r)} />
        ) : (
          (() => {
            const s = SCREENS.find((x) => x.key === route)!;
            const El = s.el;
            return <El onNavigate={(r: Route) => setRoute(r)} tel={tel} runtime={runtime} />;
          })()
        )}
      </main>
    </div>
  );
}
