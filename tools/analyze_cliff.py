"""One-shot analysis: comparison table from the cliff-probe report + telemetry (temporary tool)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reports = sorted((ROOT / "reports").glob("cliff-probe-2*.json"))
latest = reports[-1]
rep = json.loads(latest.read_text(encoding="utf-8"))
tel_path = ROOT / "reports" / "cliff-probe-hardware-telemetry.json"
tel = json.loads(tel_path.read_text(encoding="utf-8")) if tel_path.is_file() else {}

print("=" * 100)
print(f"model: {rep.get('model')}")
print(f"sha256: {rep.get('sha256')}")
print(f"server: {rep.get('server_version')}")
print(f"report file: {latest.name}")
print("=" * 100)

rows = rep.get("rows") or []
for r in rows:
    lr = r.get("load_report") or {}
    sc = lr.get("scalars") or {}
    print(f"\n[{r['row']}]  flags: {r.get('flags')}")
    print(f"  outcome={r.get('outcome')} load_s={r.get('load_s')} exit={r.get('exit_code')} oom={r.get('oom')}")
    print(f"  compute(CUDA0)={lr.get('compute_device_mib')} MiB · KV={lr.get('kv_device_mib')} MiB · "
          f"weights dev/host={lr.get('weights_device_mib')}/{lr.get('weights_host_mib')} MiB")
    print(f"  layers offloaded={lr.get('offloaded_layers')}/{lr.get('layer_total')} · "
          f"n_ctx={sc.get('n_ctx')} · n_ubatch={sc.get('n_ubatch')} · n_batch={sc.get('n_batch')} · "
          f"n_slots={sc.get('n_slots')}")
    if r.get("load_ok"):
        print(f"  output={r.get('output')!r}")
        print(f"  correct(17+26=43): {r.get('correct')} · prefill={r.get('prefill_tps')} tok/s · "
              f"decode={r.get('decode_tps')} tok/s")
    else:
        print(f"  note: {r.get('note')}")
    for d in (r.get("allocation_diagnostics") or [])[:4]:
        print(f"    ! {d}")

print("\n" + "=" * 100)
peak = tel.get("peak_vram_used_mib")
peak_ram = tel.get("peak_ram_used_mib")
print(f"peak dedicated VRAM in use (device-wide, sampled every 0.5 s): {peak} MiB")
print(f"peak system RAM in use (sampled): {peak_ram} MiB")
samples = [s for s in tel.get("samples", []) if s.get("vram_total_mib")]
if samples:
    total = samples[0]["vram_total_mib"]
    print(f"dedicated VRAM floor at the busiest sample: {total - (peak or 0)} MiB still free "
          f"(dedicated stayed {peak and round(100 * peak / total, 1)}% of {total} MiB)")

# Per-row peak during each row's window: split the sample stream by the probe timeline is
# not recorded, so device-wide peaks are reported for the whole run — labeled as such.
print("\nNote: VRAM/RAM peaks are device-wide samples over the whole three-row run; per-row "
      "buffer figures come from the engine's own load report above.")
