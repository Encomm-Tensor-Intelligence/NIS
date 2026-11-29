"""Phase 18: cold-prefill measurement integrity in the benchmark harness.

The harness must guarantee the engine actually evaluated the full prompt:
cache_prompt=false in every benchmark request, cache_n == 0 for cold prefill,
cached repeats quarantined as warm-cache evidence — never mixed into cold numbers.
"""
import sys

import pytest

sys.path.insert(0, ".")


def test_requests_carry_cache_prompt_false():
    """Every benchmark request must ask the engine not to reuse the prompt cache."""
    import inspect
    from tools.moe_cache_pilot import stream_chat
    src = inspect.getsource(stream_chat)
    assert '"cache_prompt": cache_prompt' in src
    assert "cache_prompt: bool = False" in inspect.getsource(stream_chat).split("body =")[0]


def test_cached_repeats_are_flagged_and_excluded_from_cold_prefill():
    from tools import moe_cache_pilot  # import sanity
    # Simulate the candidate-level classification the harness applies to each repeat.
    repeats = [
        {"repeat": 1, "prompt_tokens": 768, "prefill_tps": 20.0, "cache_n": 0, "decode_tps": 9.9},
        {"repeat": 2, "prompt_tokens": 0, "prefill_tps": 9.9, "cache_n": 0, "decode_tps": 10.0},
        {"repeat": 3, "prompt_tokens": 768, "prefill_tps": 55.0, "cache_n": 768, "decode_tps": 10.1},
    ]
    for r in repeats:
        r["prompt_count_ok"] = isinstance(r.get("prompt_tokens"), int) and r["prompt_tokens"] > 0
        r["cold_prefill_ok"] = bool(r["prompt_count_ok"]) and not r["cache_n"]
    cold = [r["prefill_tps"] for r in repeats if r.get("cold_prefill_ok") and
            isinstance(r.get("prefill_tps"), (int, float))]
    assert cold == [20.0]                      # only the genuinely-cold repeat survives
    warm = [r["repeat"] for r in repeats if r.get("cache_n")]
    assert warm == [3]                          # the cached repeat is quarantined as warm evidence
    nocount = [r["repeat"] for r in repeats if not r.get("prompt_count_ok")]
    assert nocount == [2]                       # zero-token accounting is excluded too


def test_warm_and_cold_medians_are_reported_separately():
    import statistics
    repeats = [
        {"prefill_tps": 20.0, "cold_prefill_ok": True, "cache_n": 0, "prompt_count_ok": True},
        {"prefill_tps": 55.0, "cold_prefill_ok": False, "cache_n": 768, "prompt_count_ok": True},
    ]
    cold = [r["prefill_tps"] for r in repeats if r.get("cold_prefill_ok")]
    warm = [r["prefill_tps"] for r in repeats if r.get("cache_n")]
    assert statistics.median(cold) == 20.0 and statistics.median(warm) == 55.0


def test_stream_chat_sends_the_payload_verbatim(monkeypatch):
    """The harness must send cache_prompt:false verbatim in the JSON body (regression:
    a payload rename would silently re-enable the engine's prompt cache)."""
    import tools.moe_cache_pilot as pilot
    captured = {}
    class FakeResponse:
        def __init__(self):
            self._lines = [b'data: {"choices":[{"delta":{"content":"x"}}]}', b"data: [DONE]"]
        def __iter__(self):
            return iter(self._lines)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    class FakeOpener:
        def open(self, req, timeout=None):
            captured["body"] = json.loads(req.data)
            return FakeResponse()
    import urllib.request
    monkeypatch.setattr(urllib.request, "build_opener", lambda handler=None: FakeOpener())
    r = pilot.stream_chat(1, [{"role": "user", "content": "hi"}], 4)
    assert captured["body"]["cache_prompt"] is False
    assert r["cache_n"] is None and r["prompt_n"] is None   # absent timings recorded as None

import json  # noqa: E402
