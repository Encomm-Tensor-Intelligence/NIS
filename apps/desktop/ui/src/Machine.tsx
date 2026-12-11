import React from "react";
import { Cpu } from "lucide-react";
import { api, usePoll } from "./api";

export function Machine({ tel }: { tel: any }) {
  const hardware = usePoll<any>(() => api.hardware(), 60000);
  const gpu = hardware?.gpus?.[0];
  const signal = (key: string) => tel?.signals?.[key]?.value;
  const total = hardware?.ram_total_mib;
  const available = signal("ram_available_mib");
  const meters = [
    ["GPU", signal("gpu_util"), 100],
    ["VRAM", signal("gpu_vram_used_mib"), signal("gpu_vram_total_mib") ?? gpu?.vram_total_mib],
    ["RAM", total && available != null ? total - available : null, total],
  ] as const;
  return <section className="machine">
    <strong><Cpu size={16}/> Local hardware</strong>
    <p>{gpu?.name || (hardware ? "CPU mode" : "Detecting hardware…")}</p>
    {meters.map(([label, used, max]) => <div key={label}>
      <div className="reading">{label}<span>{used == null ? "—" : label === "GPU" ? Math.round(used) + "%" :
        (used/1024).toFixed(1) + (max ? " / " + Math.round(max/1024) : "") + " GiB"}</span></div>
      <div className="meter">{used != null && max > 0 && <i style={{width: Math.min(100, 100*used/max)+"%"}}/>}</div>
    </div>)}
  </section>;
}
