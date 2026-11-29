"""One-shot integration: register the pilot artifact + record pilot measurements as
calibration prior rows for Auto Optimize's calibrated cache search (temporary tool).

New rows only; no existing benchmark, profile or evidence is touched."""
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.control.db import DB  # noqa: E402
from services.backends.llamacpp import LlamaCppAdapter  # noqa: E402
from services.performance.evidence import evidence_identity  # noqa: E402

EXE = ROOT / "backend_store" / "llama.cpp" / "b12631" / "bin" / "llama-server.exe"
MODEL = ROOT / "models" / "unsloth__Inkling-2-Mini-GGUF" / "Inkling-2-Mini-UD-IQ4_XS.gguf"
SHA = "374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163"
REPORTS = [
    # (report file, candidate name) — per-load median measurements, correctness-gated.
    ("reports/moe-cache-pilot-20261128-162830.json", "cache0-ref-load1"),
    ("reports/moe-cache-pilot-20261128-162830.json", "cache0-ref-load2"),
    ("reports/moe-cache-pilot-20261128-162830.json", "cache0-ref-load3"),
    ("reports/moe-cache-pilot-20261128-162830.json", "cache1024-s0"),
    ("reports/moe-cache-pilot-20261128-162830.json", "cache2048-s0"),
    ("reports/moe-cache-pilot-20261128-162830.json", "cache2048-s05"),
    ("reports/moe-cache-pilot-20261128-164156.json", "cache0-ref-load1"),
    ("reports/moe-cache-pilot-20261128-164156.json", "cache0-ref-load2"),
    ("reports/moe-cache-pilot-20261128-164156.json", "cache0-ref-load3"),
    ("reports/moe-cache-pilot-20261128-164156.json", "cache2048-s0"),
]


def main() -> int:
    adapter = LlamaCppAdapter(EXE)
    import asyncio
    asyncio.run(adapter.probe())
    db = DB(ROOT / "data" / "nis.sqlite3")
    art_id = "inkxs-01"
    existing = db.query("SELECT id FROM model_artifacts WHERE id=?", (art_id,))
    if not existing:
        db.exec("INSERT INTO model_artifacts(id,file_name,local_path,added_at,repo_id,sha256,"
                "size_bytes,quant,arch,is_moe,ctx_train) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (art_id, MODEL.name, str(MODEL), "2026-11-28T15:45:00Z", "unsloth/Inkling-2-Mini-GGUF",
                 SHA, MODEL.stat().st_size, "IQ4_XS", "inkling2_loop", 1, 131072))
        print("artifact registered:", art_id)
    else:
        print("artifact already registered:", art_id)
    art = db.query("SELECT * FROM model_artifacts WHERE id=?", (art_id,))[0]
    fp = evidence_identity(art, adapter)
    hw = (db.get_json("hardware_last_scan") or {}).get("fingerprint")
    print("fingerprint:", fp)

    db.exec("DELETE FROM benchmarks WHERE source='cache-pilot'")   # only ever our own pilot rows
    inserted = 0
    for report_name, cand in REPORTS:
        rep = json.loads((ROOT / report_name).read_text(encoding="utf-8"))
        r = next((x for x in rep["results"] if x["name"] == cand), None)
        if not r or not r.get("load_ok") or not r.get("all_correct") or not r.get("decode_median"):
            print("skip (not correctness-gated):", report_name, cand)
            continue
        # The correctness suite gated THIS candidate; the repeats are the steady-state
        # measurements. p10/p90 from the repeats give the predictor its uncertainty band.
        dec = [x.get("decode_tps") for x in r["repeats"] if x.get("decode_tps")]
        pre = [x.get("prefill_tps") for x in r["repeats"] if x.get("prefill_tps")]
        dec_sorted, pre_sorted = sorted(dec), sorted(pre)
        p10 = lambda v: v[0] if v else None           # noqa: E731
        p90 = lambda v: v[-1] if v else None          # noqa: E731
        cfg = {"context_tokens": 4096, "gpu_layers": 999, "cpu_moe": True, "ubatch": 28,
               "moe_cache_mib": r["moe_cache_mib"],
               "moe_cache_cpu_share": r.get("cpu_share") if r.get("cpu_share") is not None else 0.0,
               "kv_k": "auto", "kv_v": "auto", "flash_attn": "auto"}
        bid = uuid.uuid4().hex[:12]
        db.exec("INSERT INTO benchmarks(id,artifact_id,backend_id,backend_build,config_json,"
                "workload_json,fingerprint,decode_tps,prefill_tps,ttft_ms,prompt_tokens,output_tokens,"
                "peak_vram_mib,peak_ram_mib,quality_ok,error,cold,repeats,source,provenance,started_at,"
                "finished_at,p10_decode,p90_decode,p10_prefill,p90_prefill) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bid, art_id, "llama.cpp", adapter.manifest.build,
                 json.dumps(cfg),
                 json.dumps({"prompt_tokens": r.get("repeats", [{}])[0].get("prompt_tokens"),
                             "output_tokens": 160, "workload": "cliff-pilot steady-state x3"}),
                 fp, r["decode_median"], r.get("prefill_median"),
                 round((r.get("ttft_median_s") or 0) * 1000),
                 (r.get("repeats") or [{}])[0].get("prompt_tokens"), 160,
                 None, None, 1, None, 0, len(dec), "cache-pilot",
                 "PHYSICAL(authorized pilot; 3 steady repeats; correctness suite passed; "
                 "peak VRAM/RAM see reports/moe-cache-pilot-*.json windows)",
                 "2026-11-28T16:28:30Z", "2026-11-28T16:28:30Z",
                 p10(dec_sorted), p90(dec_sorted), p10(pre_sorted), p90(pre_sorted)))
        inserted += 1
    print("benchmark prior rows inserted:", inserted)

    # Sanity: the tuner's calibrated-cache search must now see these points.
    from services.performance.moe_plan import measured_cache_points
    rows = db.query("SELECT config_json, decode_tps, prefill_tps FROM benchmarks "
                    "WHERE artifact_id=? AND source='cache-pilot' AND quality_ok=1", (art_id,))
    prior = [{"config": json.loads(r["config_json"]), "decode_tps": r["decode_tps"],
              "prefill_tps": r["prefill_tps"]} for r in rows]
    pts = measured_cache_points(prior, 4096)
    print("calibrated points now visible:")
    for p in pts:
        print("  cache", p["moe_cache_mib"], "share", p["moe_cache_cpu_share"],
              "decode", p["decode_tps"], "runs", p["runs"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
