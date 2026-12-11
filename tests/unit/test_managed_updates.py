import json
from types import SimpleNamespace

import pytest

from services.backends import strata, updates
from services.backends.engine_manager import is_engine_busy, check_and_enforce_updates
from services.optimizer.tuner import build_plan


def test_qwen4_requires_its_exact_local_pack(tmp_path, monkeypatch):
    monkeypatch.setattr(strata, "strata_home", lambda: tmp_path)
    monkeypatch.setattr(strata, "find_engine_components", lambda: [
        {"arch":"q4_lite", "version":"0.1.76", "dir":"test"}])
    assert not strata.component_for_arch("q4_lite_other")
    trunk = tmp_path / "trunk40-UD-IQ3_XXS.gguf"
    config = tmp_path / "install/strata-qwen4-35b-a3b-ud-iq3_xxs.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"arch":"qwen4exp_q4_lite", "exe":"component:strata-q4-lite",
        "model_name":"qwen4-35b-a3b-ud-iq3_xxs", "tokenizer":str(tmp_path),
        "args":["--pack",str(tmp_path),"--native",str(trunk),"--ple-gguf",str(tmp_path/"ple.gguf")]}))
    for name in (trunk.name, "dense.bin", "index.txt", "vocab.json","merges.txt","token_type.json"):
        (tmp_path/name).touch()
    assert not strata.model_support(str(trunk),"qwen4exp").supported
    (tmp_path/"ple.gguf").touch()
    assert strata.model_support(str(trunk),"qwen4exp").supported
    assert not strata.model_support(str(tmp_path/"other.gguf"),"qwen4exp").supported
    assert not strata.model_support(str(trunk),"lfm3").supported
    for focused in (True,False):
        plan = build_plan("strata", True, {"draft"}, SimpleNamespace(kv={"general.architecture":"qwen4exp"}), focused=focused)
        assert [c["extra_args"] for c in plan["groups"][0]["configs"]] == [["--mtp","on"],["--mtp","off"]]


def test_busy_and_provider_isolation(monkeypatch):
    assert is_engine_busy("ready") and is_engine_busy("idle", active_benchmark=True)
    assert not is_engine_busy("idle")
    calls = []
    def latest(engine):
        calls.append(engine)
        return {"tag_name":"b13000"}
    monkeypatch.setattr(updates, "latest_release", latest)
    db = SimpleNamespace(get_json=lambda k: "automatic" if k.endswith("global") else {})
    r = check_and_enforce_updates(db,"llama.cpp",installed_version="12833",engine_busy=True)
    assert r["action"] == "deferred" and calls == ["llama.cpp"]
    assert updates.newer("ninfer","2026-01-01.9","2026-01-01.10")
    assert not updates.newer("llama.cpp","13172","b13171")


def test_update_rejects_missing_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(updates.registry,"STORE",tmp_path)
    db = SimpleNamespace(get_json=lambda k: None)
    with pytest.raises(RuntimeError, match="SHA-256"):
        updates.package_files("llama.cpp",{"tag_name":"b123","assets":[{"name":"llama-b123-bin-win-cpu-x64.zip"}]},db)
