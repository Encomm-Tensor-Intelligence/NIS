import React, { useState } from "react";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { api, errMsg, usePoll } from "./api";
import { Btn } from "./components";

const providers = ["strata","llama.cpp","ninfer"];
const policies = ["manual","notify","automatic"];

export function InferenceEnginesPanel({ onErr }: { backends: any[]; onErr: (msg: string) => void }) {
  const [revision, refresh] = useState(0);
  const [pending, setPending] = useState(false);
  const latest = usePoll<any>(() => api.updateNotifications(), 4000, true, revision);
  const manager = usePoll<any>(() => api.engineManager(), 60000, true, revision + ":" + latest?.checked_at);
  const busy = pending || !!latest?.running;
  const perform = async (action: () => Promise<any>) => {
    setPending(true);
    try { await action(); refresh(v => v + 1); }
    catch (e) { onErr(errMsg(e)); }
    finally { setPending(false); }
  };
  const select = (id: string | null, name: string) => <select aria-label={"Update policy for "+name}
    value={id ? manager?.policies?.[id] || "inherit" : manager?.global_policy || "manual"}
    disabled={busy || !manager} onChange={event => {
      const policy = event.target.value;
      void perform(() => api.setUpdatePolicy(id,policy));
    }}>
    {id && <option value="inherit">Default · {manager?.global_policy}</option>}
    {policies.map(p=><option key={p}>{p}</option>)}
  </select>;
  return <section className="card updates">
    <h2><ShieldCheck/> Engine updates</h2>
    <div className="update-row"><div><b>Default policy</b>
      <div className="muted small">Checks every 30 minutes while NIS is open and idle.</div></div>
      {select(null,"all engines")}
      <Btn onClick={()=>perform(api.runUpdateCheck)} disabled={busy}><RefreshCw size={15}/>{busy ? latest?.running || "Checking…" : "Check now"}</Btn>
    </div>
    {manager && providers.map(id => {
      const builds = manager.engines.filter((e:any)=>e.engine_id === id || e.engine_id.startsWith(id+"-"));
      const item = builds.find((e:any)=>e.active) || builds[0];
      const result = latest?.results?.find((r:any)=>r.engine_id===id);
      const name = item?.name || id;
      const installed = item?.installed;
      return <div key={id} className="update-row">
        <div><b>{name}</b> <span className={"pill "+(installed?"ok":"muted")}>{installed ? "Installed" : "Not installed"}</span>
          <div className="muted small">{id==="strata" ? "Signed components · "+(item?.architectures?.join(" · ") || "No local components") :
            id==="ninfer" ? "Matching CUDA package · .ninfer only" : "Numbered Windows builds · SHA-256 verified"}</div>
          {item?.path && <details><summary>Installed builds</summary>{builds.map((b:any)=><div className="mono" key={b.path}>{b.active ? "Active · " : ""}{b.path}</div>)}</details>}
          {result && <div className={"update-result "+result.action}>{result.latest_tag} {result.reason || result.action}
            {result.restart && " · Restart NIS to activate"}</div>}
        </div>
        {id==="strata" && !installed && <Btn onClick={()=>perform(()=>api.installStrata())} disabled={busy}>Install Strata</Btn>}
        {select(id,name)}
      </div>;
    })}
    <div className="caption">Last check · {latest?.checked_at ? new Date(latest.checked_at).toLocaleString() : "No checks yet"}
      {latest?.deferred_busy && " · Runtime busy, retrying on the next check"}. Automatic installs verified builds. Notify reports available versions. Manual checks run on demand.</div>
  </section>;
}
