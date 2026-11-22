import React, { useEffect, useState } from "react";
import { api } from "../api";
import { Banner, Btn, Row, StatusPill } from "../components";

export function Diagnostics() {
  const [backends, setBackends] = useState<any[]>([]);
  const [diag, setDiag] = useState<any>(null);
  const [dl, setDl] = useState<any>(null);

  useEffect(() => {
    api.backends().then(setBackends).catch(() => {});
    api.diagnostics().then(setDiag).catch(() => {});
  }, []);

  const exportDiag = () => {
    if (!diag) return;
    const blob = new Blob([JSON.stringify(diag, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `nis-diagnostics-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
  };

  const b = backends[0];
  return (
    <div className="screen">
      <h1>Diagnostics &amp; Settings</h1>
      <div className="card">
        <h2>Backend</h2>
        {b?.present ? (
          <>
            <Row k="llama.cpp">{b.version} (build {b.build}, commit {b.commit})</Row>
            <Row k="Executable"><span className="mono">{b.executable}</span></Row>
            <Row k="SHA256"><span className="mono small">{b.sha256?.slice(0, 32)}…</span></Row>
            <Row k="Verified flags">{Object.keys(b.verified_flags || {}).length} flags probed from --help of this exact build</Row>
            <Row k="Notes">{(b.notes || []).join("; ") || "—"}</Row>
          </>
        ) : (
          <Banner kind="error">llama-server not found: {b?.reason || "unknown path"}</Banner>
        )}
      </div>
      <div className="card">
        <h2>Capabilities (fail-closed)</h2>
        <Row k="Text GGUF (dense)">VERIFIED LOCALLY on RTX 3070 (loading + coherent streaming)</Row>
        <Row k="Text GGUF (MoE / Inkling)"><StatusPill status="SUPPORTED_BY_BACKEND_BUT_NOT_TESTED_LOCALLY" /></Row>
        <Row k="Vision / mmproj"><StatusPill status="UNKNOWN" /> <span className="muted">flag exists; no end-to-end image test run</span></Row>
        <Row k="Tools / function calling"><StatusPill status="UNKNOWN" /> <span className="muted">not verified end-to-end</span></Row>
        <Row k="ninfer-all adapter"><StatusPill status="UNKNOWN" /> <span className="muted">present upstream; adapter disabled until a Windows build is downloaded + validated</span></Row>
      </div>
      <div className="card">
        <h2>Diagnostics export</h2>
        <Row k="Contents">hardware, backend build/hash, model registry, benchmark summary — prompts and credentials are never included</Row>
        <Btn onClick={exportDiag} disabled={!diag}>Download diagnostics JSON</Btn>
      </div>
    </div>
  );
}
