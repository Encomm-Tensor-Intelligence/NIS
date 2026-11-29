"""Phase 21 acceptance evidence collector (read-only).

Dumps the verified outcome of the acceptance run: the durable opt-run record, the
winner's profile row, the per-engine comparison, the measured trials and the engine
list — the numbers the final acceptance report cites.
"""
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "nis.sqlite3"
BASE = "http://127.0.0.1:7331"


def api(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:  # noqa: S310 - loopback, fixed host
        return json.loads(r.read())


def main() -> int:
    job = sys.argv[1] if len(sys.argv) > 1 else None
    if not job:
        runs = api("/api/optimize/history")["runs"]
        job = next(r["id"] for r in runs if r["status"] in ("RUNNING", "COMPLETED_WITH_WINNER",
                                                            "COMPLETED_BASELINE_RETAINED"))
    out: dict[str, Any] = {"job_id": job}
    status = api(f"/api/optimize/{job}")
    result = status.get("result") or {}
    out["run_status"] = status.get("status")
    out["ok"] = result.get("ok")
    out["winner_engine"] = result.get("engine")
    out["profile_id"] = result.get("profile_id")
    out["comparison"] = result.get("comparison")
    out["cross_engine_margin"] = result.get("cross_engine_margin")
    w = result.get("winner") or {}
    out["winner_metrics"] = {k: w.get(k) for k in ("decode_tps", "prefill_tps", "ttft_ms",
                                                   "total_wall_s", "repeats_ok", "prompt_tokens",
                                                   "output_tokens", "output_target",
                                                   "reasoning_headroom", "peak_vram_mib", "load_s")}
    out["winner_config"] = w.get("config")
    out["coverage"] = result.get("coverage")
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    pid = result.get("profile_id")
    if pid:
        row = con.execute("SELECT * FROM profiles WHERE id=?", (pid,)).fetchone()
        if row:
            p = dict(row)
            p.pop("config_json", None)
            if p.get("evidence"):
                try:
                    p["evidence"] = json.loads(p["evidence"])
                except ValueError:
                    pass
            out["profile"] = p
    trials = con.execute(
        "SELECT backend_id, config_json, decode_tps, prefill_tps, quality_ok, error, workload_json "
        "FROM benchmarks WHERE job_id=? ORDER BY rowid", (job,)).fetchall()
    rows = []
    for t in trials:
        d = dict(t)
        wl = json.loads(d.pop("workload_json") or "{}")
        d["stage"] = wl.get("stage")
        tr = (wl.get("trials") or [{}])
        d["trial_detail"] = [{k: x.get(k) for k in ("decode_tps", "retrieval_passed", "finish_reason",
                                                    "output_tokens", "reasoning_headroom", "cache_n")}
                             for x in tr[:3]]
        d["config_json"] = json.loads(d["config_json"] or "{}")
        rows.append(d)
    out["benchmarks"] = rows
    out["engines_now"] = api("/api/models/inkxs-01/engines")
    dest = ROOT / "reports" / f"phase21-acceptance-evidence-{job}.json"
    dest.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("run_status", "ok", "winner_engine", "profile_id",
                                          "comparison", "winner_metrics")}, indent=1, default=str))
    print(f"full evidence: {dest}")
    return 0


from typing import Any  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
