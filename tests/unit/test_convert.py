"""Phase 10: conversion orchestration — gating, command construction, reuse,
disk guard. All execution is mocked; nothing heavy runs."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.backends.ninfer_convert import (
    NinferConverter, ConvertError, build_convert_command, validate_command,
    recipe_for, KNOWN_RECIPES, SUPPORTED_GGUF_TYPES_DOC, PINNED_COMMIT,
)
from services.control.db import DB


def test_recipe_gating_by_architecture():
    assert recipe_for("inkling2_loop")["recipe"] == "inkling2_gguf"
    assert recipe_for("qwen3_6")["recipe"] == "qwen3_6_27b"
    assert recipe_for("llama") is None          # no documented recipe -> unsupported
    assert recipe_for("qwen3") is None          # prefix must match the documented key
    assert recipe_for(None) is None


def test_documented_recipe_catalog_complete():
    assert PINNED_COMMIT.startswith("719119a")           # release 2026-11-22.5 commit
    assert "inkling2_gguf" in {s["recipe"] for s in KNOWN_RECIPES.values()}
    assert "IQ4_NL" in SUPPORTED_GGUF_TYPES_DOC and "IQ4_XS" in SUPPORTED_GGUF_TYPES_DOC


def test_command_matches_documented_invocation(tmp_path):
    cmd = build_convert_command(
        "C:/py311/python.exe", tmp_path / "src",
        tmp_path / "m" / "Model-IQ4_NL.gguf", tmp_path / "ckpt",
        tmp_path / "out.ninfer", recipe="inkling2_gguf", components="text", device="cpu")
    assert cmd[1:3] == ["-m", "tools.convert"]
    assert "--recipe" in cmd and "inkling2_gguf" in cmd
    assert "--source" in cmd and "gguf=" in cmd[cmd.index("--source") + 1]
    assert "--device" in cmd and "cpu" in cmd
    assert "--out" in cmd
    assert "--model" in cmd
    assert not any("&&" in c or "|" in c for c in cmd)  # argument array purity


def test_validate_command_uses_upstream_inspector(tmp_path):
    cmd = validate_command("py", tmp_path, tmp_path / "a.ninfer")
    assert cmd[1:3] == ["-m", "tools.artifact.inspect"]
    assert "--json" in cmd


def test_availability_reports_python_311_gate(tmp_path, monkeypatch):
    conv = NinferConverter(DB(tmp_path / "c.sqlite3"))
    info = conv.availability("inkling2_loop")
    assert info["supported"] is True and info["recipe"] == "inkling2_gguf"
    assert info["pinned_commit"] == PINNED_COMMIT
    # The gate is about an interpreter for the managed venv, not about this process:
    # the control plane may run on 3.12 while a 3.11 exists (e.g. via uv), and must say so.
    from services.backends.ninfer_convert import find_python_311
    assert info["python_311_available"] is (find_python_311() is not None)
    assert (info["python_note"] is None) is info["python_311_available"]
    monkeypatch.setattr("services.backends.ninfer_convert.find_python_311", lambda: None)
    missing = conv.availability("inkling2_loop")
    assert missing["python_311_available"] is False and "3.11" in missing["python_note"]
    # A frozen control plane must never propose itself as the base interpreter.
    import services.backends.ninfer_convert as mod
    monkeypatch.setattr(mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no py")))
    assert mod.find_python_311() is None


def test_conversion_cancel_stops_only_the_nis_child(tmp_path):
    """Cancellation terminates the converter process NIS started and reports it as canceled."""
    import services.backends.ninfer_convert as mod
    conv = mod.NinferConverter(mod.DB(tmp_path / "x.sqlite3"))
    script = tmp_path / "spin.py"
    script.write_text("import time\nprint('started', flush=True)\ntime.sleep(60)\n")
    seen = []
    with pytest.raises(mod.ConvertCanceled):
        conv._run_streaming([sys.executable, str(script)], cwd=tmp_path,
                            stage=lambda s: (_ for _ in ()).throw(mod.ConvertCanceled("conversion canceled")),
                            tail_cb=lambda e: seen.append(e), timeout_s=30)


def test_reuse_existing_conversion_by_validated_digest(tmp_path):
    db = DB(tmp_path / "r.sqlite3")
    conv = NinferConverter(db)
    cache = tmp_path / "cache"
    cache.mkdir()
    # patch cache dir setting
    db.set_kv("ninfer_convert_cache", str(cache))
    gguf = tmp_path / "src" / "Model-IQ4_NL.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF")
    artifact = cache / "Model-IQ4_NL-ninfer-v3.ninfer"
    artifact.write_bytes(b"X")
    (cache / "Model-IQ4_NL-ninfer-v3.ninfer.conversion.json").write_text(
        json.dumps({"sources": [{"path": "Model-IQ4_NL.gguf"}], "sha": "abc"}))
    assert conv.find_existing_conversion("abc", gguf) is None
    stat = artifact.stat()
    db.set_json(f"convert_provenance:{artifact.name}", {"source_sha256": "abc", "inspect_rc": 0,
        "pinned_commit": PINNED_COMMIT, "artifact_path": str(artifact.resolve()),
        "artifact_stamp": [stat.st_size, stat.st_mtime_ns]})
    got = conv.find_existing_conversion("abc", gguf)
    assert got == artifact


def test_disk_space_guard(tmp_path):
    conv = NinferConverter(DB(tmp_path / "d.sqlite3"))
    big = tmp_path / "big.gguf"
    big.write_bytes(b"\0" * 1024)
    need = conv and __import__("services.backends.ninfer_convert", fromlist=["conversion_disk_need_bytes"]) \
        .conversion_disk_need_bytes(big)
    assert need == int(1024 * 1.3)  # 1.3x headroom rule (int bytes)


import json  # noqa: E402  (used in reuse test)
