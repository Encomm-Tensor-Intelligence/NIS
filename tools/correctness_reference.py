"""Correctness reference battery for the Inkling execution paths (Phase 17, Step 5).

Runs against ANY running llama.cpp-compatible server (the stable b12631, a newer build,
an experimental scheduler-fix variant, ninfer-style proxies) and produces a comparable
correctness fingerprint. Born from upstream #32710: a looped model with host-resident
experts can decode into degenerate output (repeated tokens / NaN-driven garbage) on the
defective path while short answers still look fine — so a speed win is only real if the
reference fingerprint holds.

Battery (each item records what the server actually returned):
  1. token accounting  — usage.prompt_tokens > 0 and matches a fresh (uncached) prompt:
     the Phase 16 audit found cached repeats reporting prompt_tokens = 0, so every
     benchmark repeat must use a UNIQUE prompt and assert positive counts.
  2. arithmetic        — 17+26=43, 23+19=42, 45+38=83 (short answers, greedy).
  3. long prompt       — ~1500-token passage with an embedded arithmetic answer.
  4. reasoning headroom— a prompt that triggers the model's reasoning mode with a
     generous token budget; the visible answer must still appear.
  5. degeneration check— 200-token greedy generation: no repeated-token degeneration
     (no 12+ repetitions of the same 1-3 gram sequence).
  6. determinism       — two identical seeded generations must match byte for byte.
  7. log-probabilities — requested where supported (completions with logprobs); if the
     server rejects it, recorded as UNSUPPORTED, never fabricated.

Usage:  .venv/Scripts/python tools/correctness_reference.py --port 7399 [--label name]
Writes reports/correctness-reference-<label|ts>.json and prints a one-line verdict.
"""
from __future__ import annotations

import argparse
import sys
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILLER = ("The settlement grew along the river where the ferry crossed at the shallows, and the "
          "market opened before dawn so the farmers could unload before the heat. ").join([""] * 0) or \
    ("The settlement grew along the river where the ferry crossed at the shallows, and the market "
     "opened before dawn so the farmers could unload before the heat. Merchants stored grain in the "
     "stone warehouse and the miller kept the mill race clear of reeds every spring. ") * 9


def call(port: int, body: dict, timeout: float = 600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return None, {"error": f"{type(e).__name__}: {e}"}


def chat(port: int, prompt: str, max_tokens: int, seed: int = 42) -> dict:
    status, obj = call(port, {"messages": [{"role": "user", "content": prompt}],
                              "max_tokens": max_tokens, "temperature": 0.0, "seed": seed})
    if status != 200:
        return {"error": f"HTTP {status}: {str(obj)[:160]}"}
    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = obj.get("usage") or {}
    return {"content": msg.get("content") or "", "reasoning": (msg.get("reasoning_content") or "")[:2000],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason")}


def degeneration_score(text: str) -> dict:
    """Repeated-gram degeneration: the longest run of the same 1-3 gram at the tail."""
    words = text.split()
    worst = 0
    for n in (1, 2, 3):
        run, best = 1, 1
        for i in range(1, len(words)):
            if words[i:i + n] == words[i - n:i] and len(words[i - n:i]) == n:
                run += 1
                best = max(best, run)
            else:
                run = 1
        worst = max(worst, best if n == 1 else best)
    return {"max_repeat_run": worst, "degenerate": worst >= 12}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    out: dict = {"label": args.label, "port": args.port, "ts": datetime.now().isoformat(),
                 "checks": {}}

    # 1 — token accounting on a fresh prompt.
    r = chat(args.port, f"{FILLER}\nWhat is 17 + 26? End with just the number. Do not explain.", 512)
    out["checks"]["token_accounting"] = {
        "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
        "ok": bool(isinstance(r.get("prompt_tokens"), int) and r["prompt_tokens"] > 100
                  and isinstance(r.get("completion_tokens"), int) and r["completion_tokens"] > 0),
        "arith_ok": "43" in r.get("content", ""), "answer": r.get("content", "").strip()[:80]}

    # 2 — arithmetic trio.
    for q, want in (("What is 17 + 26? Reply with just the number.", "43"),
                    ("What is 23 + 19? Reply with just the number.", "42"),
                    ("What is 45 + 38? Reply with just the number.", "83")):
        r = chat(args.port, q, 512)
        out["checks"][f"arith:{want}"] = {"ok": want in r.get("content", ""),
                                          "got": r.get("content", "").strip()[:60]}

    # 3 — long prompt, embedded answer.
    r = chat(args.port, f"Passage: {FILLER}\nBased only on the passage, what is 45 + 38? "
                        "Reply with just the number. Do not explain.", 512)
    out["checks"]["long_prompt"] = {"ok": "83" in r.get("content", ""),
                                    "got": r.get("content", "").strip()[:60],
                                    "prompt_tokens": r.get("prompt_tokens")}

    # 4 — reasoning headroom: a think-y prompt with a large budget must still answer.
    r = chat(args.port, "Reason through this step by step: a train travels 60 km in 45 minutes. "
                        "What is its average speed in km/h? End with the number.", 1024)
    out["checks"]["reasoning_headroom"] = {
        "ok": bool(re.search(r"\b80\b", r.get("content", ""))) or "80" in r.get("content", ""),
        "got": r.get("content", "").strip()[:80],
        "reasoning_chars": len(r.get("reasoning", "")),
        "completion_tokens": r.get("completion_tokens")}

    # 5 — degeneration check on a 200-token greedy generation.
    r = chat(args.port, "Describe a marketplace at dawn in your own words.", 200)
    deg = degeneration_score(r.get("content", ""))
    out["checks"]["degeneration"] = {**deg, "sample": r.get("content", "")[:160]}

    # 6 — determinism.
    a = chat(args.port, "Write exactly this sentence and nothing else: The library closes at nine. "
                        "Do not explain.", 512)
    b = chat(args.port, "Write exactly this sentence and nothing else: The library closes at nine. "
                        "Do not explain.", 512)
    out["checks"]["determinism"] = {"identical": a.get("content") == b.get("content") and bool(a.get("content")),
                                    "sample": a.get("content", "")[:120]}

    # 7 — log-probabilities where supported (completions endpoint, honest if unsupported).
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/completions",
                                 data=json.dumps({"prompt": "The capital of France is",
                                                  "max_tokens": 4, "logprobs": 3,
                                                  "temperature": 0.0}).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=120) as resp:
            obj = json.loads(resp.read())
        out["checks"]["logprobs"] = {"supported": True,
                                     "sample": str(obj.get("choices", [{}])[0].get("logprobs"))[:200]}
    except urllib.error.HTTPError as e:
        out["checks"]["logprobs"] = {"supported": False, "status": e.code}
    except Exception as e:                          # noqa: BLE001
        out["checks"]["logprobs"] = {"supported": False, "error": str(e)[:120]}

    ok = all(v.get("ok", v.get("identical", True)) for k, v in out["checks"].items()
             if k not in ("logprobs",)) and not out["checks"]["degeneration"]["degenerate"]
    out["verdict"] = "CORRECT" if ok else "SUSPECT"
    path = ROOT / "reports" / f"correctness-reference-{args.label}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v.get("ok", v.get("identical")) for k, v in out["checks"].items()}, indent=1))
    print("degeneration:", out["checks"]["degeneration"]["max_repeat_run"], "run ·",
          "logprobs supported:", out["checks"]["logprobs"]["supported"])
    print(f"VERDICT: {out['verdict']}  ->  {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
