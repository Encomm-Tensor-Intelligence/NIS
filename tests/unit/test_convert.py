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


def test_availability_reports_python_311_gate(tmp_path):
    conv = NinferConverter(DB(tmp_path / "c.sqlite3"))
    info = conv.availability("inkling2_loop")
    assert info["supported"] is True and info["recipe"] == "inkling2_gguf"
    assert info["pinned_commit"] == PINNED_COMMIT
    # this repo runs 3.12 in dev; the gate must state the 3.11 requirement honestly
    if sys.version_info[:2] != (3, 11):
        assert info["python_311_available"] is False
        assert "3.11" in info["python_note"]


def test_reuse_existing_conversion_by_sidecar(tmp_path):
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
