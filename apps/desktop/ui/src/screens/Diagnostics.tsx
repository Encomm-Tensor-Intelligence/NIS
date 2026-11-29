import React, { useEffect, useState } from "react";
import { api, errMsg, fmtBytes, usePoll } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";
import { InferenceEnginesPanel } from "../InferenceEnginesPanel";

type Note = { kind: "info" | "warn" | "error"; text: string };

/**
 * Engines and diagnostics. Everything shown here is read from the running control plane:
 * what is installed, what has actually been verified on this computer, and what is missing.
 */
export function Diagnostics({ onNavigate }: any) {
  const [diag, setDiag] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [note, setNote] = useState<Note | null>(null);
  const [install, setInstall] = useState<{ id: string; backend: string } | null>(null);
  const [variant, setVariant] = useState<string>("");
  const [mayaUrl, setMayaUrl] = useState("http://127.0.0.1:8080");
  const [mayaCheckout, setMayaCheckout] = useState("");
  const [mayaBusy, setMayaBusy] = useState(false);
  const [mayaCheck, setMayaCheck] = useState<any>(null);
  const [ttl, setTtl] = useState<string>("");

  const backends = usePoll<any[]>(() => api.backends(), install ? 5000 : 20000) || [];
  const installProgress = usePoll<any>(() => api.installStatus(install!.id), 1000, !!install);

  useEffect(() => { api.diagnostics().then(setDiag).catch(() => {}); }, []);
  useEffect(() => {
    if (installProgress && ["done", "error", "canceled"].includes(installProgress.status)) {
      const p = installProgress;
      setInstall(null);
      setNote(p.status === "done"
        ? { kind: "info", text: `${p.backend_id} ${p.variant ? `(${p.variant}) ` : ""}installed and verified.${p.previous_kept_at ? " The previous copy was kept." : ""}` }
        : { kind: "error", text: `Installation did not finish: ${p.error || p.status}` });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [installProgress?.status]);

  useEffect(() => { api.settings().then((s) => setTtl(String(s.evidence_ttl_hours))).catch(() => {}); }, []);
  const maya = backends.find((b: any) => b.backend_id === "maya");
  useEffect(() => { if (maya?.checkout_dir != null && !mayaCheckout) setMayaCheckout(maya.checkout_dir || ""); }, [maya?.checkout_dir]);

  const startInstall = async (backendId: string) => {
    setErr(null); setNote(null);
    try {
      const r = await api.installBackend(backendId, variant || undefined);
      setInstall({ id: r.install_id, backend: backendId });
    } catch (e) { setErr(errMsg(e)); }
  };

  const attach = async () => {
    setErr(null); setNote(null);
    try { await api.attachServer("maya", mayaUrl.trim()); setNote({ kind: "info", text: "Attached. NIS can now measure this Maya server from Auto Optimize (Advanced)." }); }
    catch (e) { setErr(errMsg(e)); }
  };

  const runMayaCheck = async () => {
    setErr(null); setMayaBusy(true);
    try {
      if (mayaCheckout.trim() !== (maya?.checkout_dir || "")) await api.mayaCheckout(mayaCheckout.trim() || null);
      const r = await api.mayaCheck();
      setMayaCheck(r.check || {});
    } catch (e) { setErr(errMsg(e)); } finally { setMayaBusy(false); }
  };

  const exportDiag = () => {
    if (!diag) return;
    const blob = new Blob([JSON.stringify(diag, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `nis-diagnostics-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const llama = backends.find((b: any) => b.backend_id === "llama.cpp");
  const installBusy = !!install;
  const dl = installProgress?.download_progress;
  const shownProgress = dl != null ? `${(dl * 100).toFixed(0)}%` : installProgress?.last?.stage || "starting";

  return (
    <div className="screen">
      <h1>Engines &amp; Diagnostics <span className="muted h-sub">what is installed, and what has really been verified on this computer</span></h1>
      {err && <Banner kind="error">{err}</Banner>}
      {note && <Banner kind={note.kind}>{note.text}</Banner>}
      {installBusy && (
        <Banner kind="info">
          Installing {install.backend}… {shownProgress}. Files are checked against the publisher's SHA-256 before anything is run.
        </Banner>
      )}

      {backends.map((b: any) => (
        <div key={b.backend_id} className="card">
          <h2>{b.backend_id} <StatusPill status={b.status} title={b.reason} /></h2>
          {b.reason && <p className="small" style={{ marginTop: 0 }}>{b.reason}</p>}
          {b.present && (
            <>
              <Row k="Version">{b.version || "unknown"}{b.build ? ` · build ${b.build}` : ""}{b.commit ? ` · ${b.commit}` : ""}</Row>
              {b.executable && <Row k="Installed at"><span className="mono small">{b.executable}</span></Row>}
              {b.sha256 && <Row k="SHA-256"><span className="mono small">{String(b.sha256).slice(0, 24)}…</span></Row>}
              {b.architectures_verified_here && (
                <Row k="Verified here">
                  {b.architectures_verified_here.length
                    ? b.architectures_verified_here.join(", ") + " (loaded and answered correctly on this computer)"
                    : "no model has been verified yet — run Auto Optimize on a model"}
                </Row>
              )}
              {(b.notes || []).map((n: string, i: number) => <div key={i} className="muted small">{n}</div>)}
            </>
          )}
          {!b.present && b.managed && b.install?.recommended && (
            <div className="install-box">
              <p className="small" style={{ marginTop: 0 }}>
                Recommended for this computer: <b>{b.install.variants?.[b.install.recommended]?.label}</b> — {b.install.reason}.
              </p>
              <Row k="Version to install">
                <select value={variant || b.install.recommended} onChange={(e) => setVariant(e.target.value)} aria-label="Engine version">
                  {Object.entries(b.install.variants || {}).map(([k, v]: [string, any]) => (
                    <option key={k} value={k}>{v.label} · {fmtBytes(v.download_mib * 1048576)} download</option>
                  ))}
                </select>
              </Row>
              <Btn kind="primary" onClick={() => startInstall(b.backend_id)} disabled={installBusy}>Download and install</Btn>
              <span className="muted small" style={{ marginLeft: 8 }}>Only this app's own folder is written to; nothing system-wide.</span>
            </div>
          )}
          {b.backend_id === "maya" && (
            <div className="install-box">
              {b.build_prerequisites && (
                <Row k="Building it yourself needs">
                  CUDA toolkit ({b.build_prerequisites.cuda_toolkit_nvcc ? "found" : "not found"}), Visual Studio C++ tools ({b.build_prerequisites.msvc ? "found" : "not found"}),
                  Python 3.10+ ({b.build_prerequisites.python_310_plus ? "found" : "not found"}). NIS never installs system tools for you.
                </Row>
              )}
              {b.build_note && <p className="muted small">{b.build_note}</p>}
              <Row k="Latest release checked">
                {b.release?.releases?.[0] ? `${b.release.releases[0].tag}: ${b.release.releases[0].asset_count} downloadable file${b.release.releases[0].asset_count === 1 ? "" : "s"}` : b.release?.note || "not checked yet"}
              </Row>
              <Row k="Maya folder (optional)"><input style={{ flex: 1, minWidth: 240 }} value={mayaCheckout} onChange={(e) => setMayaCheckout(e.target.value)} placeholder="path to a Project Maya checkout" aria-label="Maya checkout folder" /></Row>
              <Btn onClick={runMayaCheck} disabled={mayaBusy}>{mayaBusy ? "Checking…" : "Check latest release and prerequisites"}</Btn>
              {mayaCheck?.error && <Banner kind="warn">{mayaCheck.error}</Banner>}
              {mayaCheck?.check_output && <pre className="logs">{mayaCheck.check_output.slice(-2500)}</pre>}
              <Row k="Already running Maya?">
                <input style={{ minWidth: 220 }} value={mayaUrl} onChange={(e) => setMayaUrl(e.target.value)} aria-label="Maya server address" />
                <Btn onClick={attach} disabled={!mayaUrl.trim()}>Attach</Btn>
                {backends.some((x: any) => x.backend_id === "maya" && x.status === "ATTACHED") && <Btn onClick={() => api.detachServer("maya").catch((e) => setErr(errMsg(e)))}>Detach</Btn>}
                <span className="muted small">NIS can measure an attached server but cannot load models into it or tune it.</span>
              </Row>
            </div>
          )}
        </div>
      ))}

      <InferenceEnginesPanel backends={backends} onErr={setErr} />
    {(() => {
        const candRow = backends.find((b: any) => b.backend_id === "llama.cpp-candidates");
        const cands: any[] = candRow?.candidates || [];
        const activated: { path?: string; build?: string } | null = candRow?.activated || null;
        return (
          <div className="card">
            <h2>Alternative llama.cpp builds <span className="muted h-sub">registered candidates — the pinned engine is never replaced on disk</span></h2>
            {!cands.length && <p className="muted small">No candidate builds registered. Register an official release you downloaded yourself; NIS probes it in place (build, commit, SHA-256) and benchmarks it against the pinned engine without touching it.</p>}
            {cands.map((c: any) => (
              <Row key={c.path} k={c.present ? `${c.build || "?"} (${c.commit || "?"})` : c.path}>
                {c.present
                  ? <span className="small mono">{c.path}</span>
                  : <span className="warn-text small">{c.error}</span>}
                {activated?.path === c.path
                  ? <span className="pill ok" style={{ marginLeft: 8 }}>ACTIVE after restart</span>
                  : null}
                {c.present && activated?.path !== c.path && (
                  <Btn small onClick={async () => {
                    try { await api.activateLlamaCandidate(c.path); setErr(null); setNote({ kind: "info", text: `Activated ${c.build}. Takes effect next time the app starts. The pinned engine stays on disk and every engine keeps its own measured profiles.` }); } catch (e: any) { setErr(errMsg(e)); }
                  }} ariaLabel={`Activate ${c.build}`}>Activate for next start</Btn>
                )}
                <Btn small onClick={async () => {
                  try { await api.deactivateLlamaCandidate(); setNote({ kind: "info", text: "Next start uses the pinned engine again. Both engines keep their own profiles." }); } catch (e: any) { setErr(errMsg(e)); }
                }} ariaLabel="Back to pinned engine">Use pinned engine</Btn>
                <Btn small kind="danger" onClick={async () => {
                  try { await api.removeLlamaCandidate(c.path); } catch (e: any) { setErr(errMsg(e)); }
                }} ariaLabel="Remove registration">Remove registration</Btn>
              </Row>
            ))}
            {activated && activated.path && !cands.some((c: any) => c.path === activated.path) && (
              <Banner kind="warn">An activated candidate path is no longer registered: {activated.path}. Next start falls back to the pinned engine.</Banner>
            )}
            <CandidateRegister />
            {activated?.build && <p className="muted small">Running engine after restart: candidate build {activated.build}. Profiles are kept per engine — switching back restores the pinned engine's own measured profiles.</p>}
          </div>
        );
      })()}


      <div className="card">
        <h2>What NIS does not claim</h2>
        <Row k="Image input">Not verified. Models run as text-only here even when the publisher ships a vision component.</Row>
        <Row k="Tool calling">Not verified end to end.</Row>
        <Row k="Speed">Every speed shown is measured on this computer. Estimates are always labeled as estimates.</Row>
      </div>

      <div className="card">
        <h2>Settings</h2>
        <Row k="Reuse measurements for">
          <input type="number" min={0.25} max={720} step={0.25} value={ttl} aria-label="Hours" style={{ width: 110 }}
                 onChange={(e) => setTtl(e.target.value)} /> hours
          <Btn onClick={async () => {
            const v = Number(ttl);
            if (!(v >= 0.25 && v <= 720)) { setErr("Enter a number of hours between 0.25 and 720."); return; }
            try { await api.setSettings({ evidence_ttl_hours: v }); setNote({ kind: "info", text: "Saved. Auto Optimize re-measures a model when its last result is older than this, or when the model, engine or hardware changes." }); } catch (e) { setErr(errMsg(e)); }
          }}>Save</Btn>
          <span className="muted small">If the result of an earlier Auto Optimize is younger than this, it is reused instead of re-measured.</span>
        </Row>
        {diag?.data_dir && <Row k="Data folder"><span className="mono small">{diag.data_dir}</span></Row>}
        <Row k="Other screens"><Btn onClick={() => onNavigate("telemetry")}>Live telemetry</Btn></Row>
      </div>

      <div className="card">
        <h2>Diagnostics file</h2>
        <Row k="Contents">hardware, engine versions, model names and measured results — never file paths, prompts or credentials</Row>
        <Btn onClick={exportDiag} disabled={!diag}>Save diagnostics file</Btn>
      </div>
    </div>
  );
}


function CandidateRegister() {
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ kind: "info" | "warn" | "error"; text: string } | null>(null);
  return (
    <div style={{ marginTop: 10 }}>
      <Row k="Register a build">
        <input style={{ flex: 1, minWidth: 240 }} value={path} onChange={(e) => setPath(e.target.value)}
               placeholder="path to a llama-server.exe you downloaded yourself" aria-label="Candidate build path" />
        <Btn small onClick={async () => {
          if (!path.trim()) { setMsg({ kind: "warn", text: "Enter the path to the candidate llama-server.exe first." }); return; }
          setBusy(true); setMsg(null);
          try {
            const r = await api.registerLlamaCandidate(path.trim());
            setMsg({ kind: "info", text: `Registered: build ${r.candidate?.build}, commit ${r.candidate?.commit || "?"}, SHA-256 recorded. Benchmark it with the pilot harness before activating anything.` });
          } catch (e: any) { setMsg({ kind: "error", text: errMsg(e) }); }
          finally { setBusy(false); }
        }} disabled={busy || !path.trim()}>Register and probe</Btn>
      </Row>
      {msg && <Banner kind={msg.kind}>{msg.text}</Banner>}
    </div>
  );
}
