"""SQLite state: model registry, benchmarks, profiles, fingerprints, downloads.

WAL mode, stdlib sqlite3 (no extra dep). All timestamps UTC ISO. Nullable-safe.
"""
from __future__ import annotations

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
CREATE INDEX IF NOT EXISTS idx_artifacts_repo ON model_artifacts(repo_id);
CREATE INDEX IF NOT EXISTS idx_benchmarks_artifact ON benchmarks(artifact_id);
"""



class DB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.Lock()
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
        }
        for c, decl in add.items():
            if decl and c not in cols:
                try:
                    self.conn.execute(f"ALTER TABLE profiles ADD COLUMN {c} {decl}")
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

    def exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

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
        return json.loads(v) if v else None

    def set_json(self, key: str, value: Any) -> None:
        self.set_kv(key, json.dumps(value))


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"
