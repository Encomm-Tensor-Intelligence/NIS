"""SQLite state: model registry, benchmarks, profiles, fingerprints, downloads.

WAL mode, stdlib sqlite3 (no extra dep). All timestamps UTC ISO. Nullable-safe.
"""
from __future__ import annotations

from contextlib import contextmanager

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_folders (
  id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE,
  recursive INTEGER DEFAULT 1, enabled INTEGER DEFAULT 1,
  added_at TEXT, last_scan TEXT, status TEXT DEFAULT 'pending',
  error TEXT, discovered INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS kv (
  key TEXT PRIMARY KEY, value TEXT
);
CREATE TABLE IF NOT EXISTS hardware_fingerprints (
  id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, scanned_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_artifacts (
  id TEXT PRIMARY KEY,
  repo_id TEXT, revision TEXT,
  file_name TEXT NOT NULL, local_path TEXT NOT NULL UNIQUE,
  size_bytes INTEGER, sha256 TEXT, etag TEXT,
  quant TEXT, arch TEXT, ctx_train INTEGER, is_moe INTEGER,
  n_params_total INTEGER, n_params_active INTEGER,
  source TEXT NOT NULL DEFAULT 'download',   -- download | import
  artifact_kind TEXT NOT NULL DEFAULT 'gguf',-- gguf | mmproj | other
  added_at TEXT NOT NULL,
  notes TEXT
);
CREATE TABLE IF NOT EXISTS downloads (
  id TEXT PRIMARY KEY, repo_id TEXT NOT NULL, file_name TEXT NOT NULL,
  revision TEXT, dest_path TEXT NOT NULL, expected_size INTEGER,
  status TEXT NOT NULL,                      -- queued|running|paused|done|error|canceled
  bytes_done INTEGER DEFAULT 0, error TEXT,
  started_at TEXT, finished_at TEXT, kind TEXT DEFAULT 'gguf'
);
CREATE TABLE IF NOT EXISTS benchmarks (
  id TEXT PRIMARY KEY, artifact_id TEXT, backend_id TEXT, backend_build TEXT,
  config_json TEXT NOT NULL, workload_json TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  prefill_tps REAL, decode_tps REAL, ttft_ms REAL, e2e_tps REAL,
  prompt_tokens INTEGER, output_tokens INTEGER,
  peak_vram_mib INTEGER, peak_ram_mib INTEGER,
  cold INTEGER, repeats INTEGER, p10_decode REAL, p90_decode REAL, p10_prefill REAL, p90_prefill REAL,
  quality_ok INTEGER, error TEXT,
  started_at TEXT, finished_at TEXT,
  provenance TEXT NOT NULL DEFAULT 'measured'
);
CREATE TABLE IF NOT EXISTS profiles (
  id TEXT PRIMARY KEY, name TEXT NOT NULL,
  artifact_id TEXT, backend_id TEXT, backend_build TEXT,
  config_json TEXT NOT NULL, fingerprint TEXT,
  objective TEXT,                             -- speed|balanced|max_context
  created_at TEXT, updated_at TEXT,
  validation_state TEXT,                      -- unvalidated|validated|rolled_back
  benchmark_id TEXT
);
CREATE TABLE IF NOT EXISTS telemetry_retention (
  metric TEXT PRIMARY KEY, max_points INTEGER
);
-- One durable row per Auto Optimize run. Written when the run starts and updated as
-- trials complete, so a crash, cancellation or failed verification cannot erase the
-- evidence that was already measured (Phase 12: results lifecycle).
CREATE TABLE IF NOT EXISTS opt_runs (
  id TEXT PRIMARY KEY,
  artifact_id TEXT, model_label TEXT, model_path TEXT, model_sha256 TEXT, quant TEXT, arch TEXT, is_moe INTEGER,
  backend_id TEXT, backend_build TEXT, hardware_fingerprint TEXT,
  objective TEXT, requested_context INTEGER, effective_context INTEGER,
  workload_json TEXT, status TEXT NOT NULL DEFAULT 'RUNNING',
  winner_profile_id TEXT,
  decode_tps REAL, prefill_tps REAL, ttft_ms REAL, tested_ctx INTEGER,
  trials_json TEXT, result_json TEXT, error TEXT,
  started_at TEXT NOT NULL, updated_at TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS optimizer_repeats (
 job_id TEXT NOT NULL, measurement TEXT NOT NULL, repeat_no INTEGER NOT NULL, client INTEGER NOT NULL,
 evidence TEXT NOT NULL, PRIMARY KEY(job_id, measurement, repeat_no, client)
);
CREATE INDEX IF NOT EXISTS idx_opt_runs_artifact ON opt_runs(artifact_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_repo ON model_artifacts(repo_id);
CREATE INDEX IF NOT EXISTS idx_benchmarks_artifact ON benchmarks(artifact_id);
CREATE INDEX IF NOT EXISTS idx_profiles_artifact ON profiles(artifact_id);
"""

# Evidence older than this is re-measured even when nothing changed (drivers, thermals,
# background load drift). User-adjustable through the `evidence_ttl_hours` setting.
DEFAULT_EVIDENCE_TTL_HOURS = 24



class DB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.RLock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(_SCHEMA)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self._migrate()
            self.conn.commit()

    def _migrate(self) -> None:
        """Additive, idempotent migrations (never destructive)."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(profiles)")}
        add = {
            "recommended": "INTEGER DEFAULT 0",
            "objective": None,  # exists already; guard anyway
            "decode_tps": "REAL",
            "prefill_tps": "REAL",
            "ttft_ms": "REAL",
            "tested_ctx": "INTEGER",
            "peak_vram_mib": "INTEGER",
            "model_label": "TEXT",
            "quant": "TEXT",
            "artifact_sha256": "TEXT",
            "hardware_fingerprint": "TEXT",
            "workload": "TEXT",
            "conclusion": "TEXT",                   # tuner verdict that produced this profile
            "uncertainty": "TEXT",                  # JSON: spreads and improvement vs reference
            "evidence": "TEXT",                     # JSON: what the search covered and skipped
        }
        for c, decl in add.items():
            if decl and c not in cols:
                try:
                    self.conn.execute(f"ALTER TABLE profiles ADD COLUMN {c} {decl}")
                except sqlite3.OperationalError:
                    pass
        bcols = {r["name"] for r in self.conn.execute("PRAGMA table_info(benchmarks)")}
        badd = {
            "hardware_fingerprint": "TEXT",
            "source": "TEXT DEFAULT 'benchmark'",   # benchmark | competition | optimizer
            "e2e_tps": None,                        # exists in the base schema; guard anyway
            "load_s": "REAL",
        }
        for c, decl in badd.items():
            if decl and c not in bcols:
                try:
                    self.conn.execute(f"ALTER TABLE benchmarks ADD COLUMN {c} {decl}")
                except sqlite3.OperationalError:
                    pass
        dcols = {r["name"] for r in self.conn.execute("PRAGMA table_info(downloads)")}
        if "sha256_expected" not in dcols:
            try:
                self.conn.execute("ALTER TABLE downloads ADD COLUMN sha256_expected TEXT")
            except sqlite3.OperationalError:
                pass
        # Every benchmark trial belongs to exactly one optimization job.
        if "job_id" not in {r["name"] for r in self.conn.execute("PRAGMA table_info(benchmarks)")}:
            try:
                self.conn.execute("ALTER TABLE benchmarks ADD COLUMN job_id TEXT")
                self.conn.execute("CREATE INDEX IF NOT EXISTS idx_benchmarks_job ON benchmarks(job_id)")
            except sqlite3.OperationalError:
                pass
        acols = {r["name"] for r in self.conn.execute("PRAGMA table_info(model_artifacts)")}
        aadd = {
            "folder_id": "TEXT",
            "availability": "TEXT DEFAULT 'available'",   # available | missing
            "scan_status": "TEXT",                         # ok | metadata-error | partial
            "origin": None,                                # exists: download|import
            "format": None,                                # exists: artifact_kind
        }
        for c, decl in aadd.items():
            if decl and c not in acols:
                try:
                    self.conn.execute(f"ALTER TABLE model_artifacts ADD COLUMN {c} {decl}")
                except sqlite3.OperationalError:
                    pass

    @contextmanager
    def service_lease(self):
        """One live control service may recover and manage jobs in this database."""
        lease = sqlite3.connect(self.path + ".owner", timeout=0)
        try:
            try:
                lease.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise RuntimeError(f"cannot take exclusive service ownership for {self.path}: {exc}") from exc
            yield
        finally:
            lease.close()

    @contextmanager
    def transaction(self):
        """Group synchronous writes on this shared connection, including nested DB helpers."""
        with self._lock:
            if self.conn.in_transaction:
                yield
            else:
                with self.conn:
                    self.conn.execute("BEGIN")
                    yield

    def exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.transaction():
            cur = self.conn.execute(sql, params)
            return cur

    def recommend(self, profile: dict, benchmark: dict | None = None) -> None:
        """Publish a complete profile and its recommendation atomically."""
        cols = tuple(profile)
        with self.transaction():
            if benchmark:
                keys = tuple(benchmark)
                self.conn.execute(f"INSERT INTO benchmarks({','.join(keys)}) VALUES({','.join('?' for _ in keys)})",
                                  tuple(benchmark[k] for k in keys))
            self.conn.execute(
                "UPDATE profiles SET recommended=0 WHERE artifact_id=? AND fingerprint=? AND objective=? AND tested_ctx=? "
                "AND (objective!='server' OR json_extract(config_json,'$.parallel_slots') IS ?)",
                (profile["artifact_id"], profile["fingerprint"], profile["objective"], profile["tested_ctx"],
                 json.loads(profile["config_json"]).get("parallel_slots")))
            self.conn.execute(f"INSERT INTO profiles({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
                              tuple(profile[c] for c in cols))

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_kv(self, key: str) -> str | None:
        rows = self.query("SELECT value FROM kv WHERE key=?", (key,))
        return rows[0]["value"] if rows else None

    def set_kv(self, key: str, value: str) -> None:
        self.exec("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, value))

    def get_json(self, key: str) -> Any:
        v = self.get_kv(key)
        if not v:
            return None
        try:
            return json.loads(v)
        except ValueError:
            return None

    def set_json(self, key: str, value: Any) -> None:
        self.set_kv(key, json.dumps(value))

    def setting(self, key: str, default: Any = None) -> Any:
        """User-adjustable settings live in the kv table under `setting:<name>`."""
        v = self.get_json("setting:" + key)
        return default if v is None else v

    def set_setting(self, key: str, value: Any) -> None:
        self.set_json("setting:" + key, value)

    # ---- optimization-run records (durable results lifecycle) -----------------
    OPT_RUN_COLUMNS = ("id", "artifact_id", "model_label", "model_path", "model_sha256", "quant", "arch", "is_moe",
                       "backend_id", "backend_build", "hardware_fingerprint", "objective", "requested_context",
                       "effective_context", "workload_json", "status", "winner_profile_id", "decode_tps",
                       "prefill_tps", "ttft_ms", "tested_ctx", "trials_json", "result_json", "error",
                       "started_at", "updated_at", "finished_at")

    def record_repeat(self, job_id, measurement, repeat, client, evidence):
        self.exec("INSERT INTO optimizer_repeats VALUES(?,?,?,?,?)",
                  (job_id, measurement, repeat, client, json.dumps(evidence)))

    def opt_run_start(self, row: dict[str, Any]) -> None:
        cols = [c for c in self.OPT_RUN_COLUMNS if c in row]
        with self._lock:
            self.conn.execute(
                f"INSERT INTO opt_runs({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) "
                "ON CONFLICT(id) DO UPDATE SET " + ",".join(f"{c}=excluded.{c}" for c in cols if c != "id"),
                tuple(row[c] for c in cols))
            self.conn.commit()

    def opt_run_update(self, job_id: str, **fields: Any) -> None:
        fields["updated_at"] = now_iso()
        cols = [c for c in fields if c in self.OPT_RUN_COLUMNS]
        if not cols:
            return
        with self.transaction():
            self.conn.execute(
                f"UPDATE opt_runs SET {','.join(f'{c}=?' for c in cols)} WHERE id=?",
                tuple(fields[c] for c in cols) + (job_id,))

    def opt_run_get(self, job_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM opt_runs WHERE id=?", (job_id,))
        return rows[0] if rows else None

    def opt_runs_list(self, artifact_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if artifact_id:
            return self.query("SELECT * FROM opt_runs WHERE artifact_id=? ORDER BY started_at DESC, rowid DESC LIMIT ?",
                              (artifact_id, int(limit)))
        return self.query("SELECT * FROM opt_runs ORDER BY started_at DESC, rowid DESC LIMIT ?", (int(limit),))

    def import_legacy_opt_runs(self) -> int:
        """Bring optimization results saved before the opt_runs table existed into it.

        They were stored as opaque blobs under `opt-run:<job id>` in the kv table —
        queryable but invisible to the user. Import classifies and shows them in the
        history; the original blobs are left untouched.
        """
        imported = 0
        for row in self.query("SELECT key, value FROM kv WHERE key LIKE 'opt-run:%'"):
            try:
                result = json.loads(row["value"] or "{}")
            except ValueError:
                continue
            job_id = row["key"].split(":", 1)[1]
            if self.opt_run_get(job_id):
                continue
            events = result.get("events") or []
            started = finished = None
            if events and isinstance(events[0].get("ts"), (int, float)):
                started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(events[0]["ts"]))
                last = events[-1].get("ts")
                if isinstance(last, (int, float)):
                    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last))
            trials = [{"stage": (t.get("stage") or "trial"), "config": t.get("config"),
                       "decode_tps": t.get("decode_tps"), "prefill_tps": t.get("prefill_tps"),
                       "error": t.get("error")}
                      for t in (result.get("results") or (result.get("attempts") or []))]
            winner = result.get("winner") or result
            self.opt_run_start({
                "id": job_id, "artifact_id": result.get("artifact_id"),
                "model_label": result.get("model_label") or "(run recorded before model identity was stored)",
                "backend_id": result.get("backend_id"), "objective": result.get("objective"),
                "requested_context": result.get("context_tokens"),
                "effective_context": result.get("context_tokens"),
                "status": classify_opt_run(result),
                "decode_tps": result.get("decode_tps") or winner.get("decode_tps"),
                "prefill_tps": result.get("prefill_tps") or winner.get("prefill_tps"),
                "ttft_ms": result.get("ttft_ms") or winner.get("ttft_ms"),
                "tested_ctx": result.get("minimum_tested_fill"),
                "trials_json": json.dumps(trials[-400:], default=str),
                "result_json": row["value"], "error": result.get("reason") if not result.get("ok") else None,
                "started_at": started or now_iso(), "finished_at": finished,
            })
            imported += 1
        return imported

    def mark_interrupted_optimizations(self) -> int:
        """Runs still marked RUNNING at startup never finished: the process died under them.

        Their trials (already persisted row by row) and their partial state stay; the status
        says INTERRUPTED instead of pretending the run is still going.
        """
        now = now_iso()
        with self._lock:
            cur = self.conn.execute(
                "UPDATE opt_runs SET status='INTERRUPTED', finished_at=?, "
                "error=COALESCE(error, 'the application was closed or restarted while this optimization was running') "
                "WHERE status IN ('RUNNING', 'CANCELLING')", (now,))
            self.conn.commit()
            return cur.rowcount


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def classify_opt_run(result: dict[str, Any]) -> str:
    """Final status of an optimization run, from the stored result (shared by the API and
    the legacy-record import)."""
    if result.get("reused"):
        return "COMPLETED_WITH_WINNER" if result.get("profile_id") else "COMPLETED_NO_VALID_CANDIDATE"
    # Legacy blobs (pre-history runs) have no `ok` flag at all: a bare measurement row with
    # a conclusion and measured speeds is a completed run whose top level IS the winner.
    won = result.get("ok") or ("ok" not in result and bool(result.get("decode_tps") or result.get("conclusion")))
    if won:
        conclusion = str(result.get("conclusion") or "")
        if "retained" in conclusion:
            return "COMPLETED_BASELINE_RETAINED"
        return "COMPLETED_WITH_WINNER"
    if result.get("reason") == "canceled":
        return "CANCELLED"
    return "COMPLETED_NO_VALID_CANDIDATE"
