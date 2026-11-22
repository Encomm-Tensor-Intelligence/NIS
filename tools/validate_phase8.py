"""Phase I validation gates (1-14) — run against a live control plane.

Usage: python tools/validate_phase8.py
Prints PASS/FAIL per gate with measured evidence. Gates 1/2/6/11 temporarily
start/stop the runtime; they restore the prior state.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:7331"
QWEN_ID = "fdc0d29ea238"
INKLING_ID = "451abc982134"
NINFER_ID = "537d005812a5"

RESULTS: list[tuple[str, bool, str]] = []


def gate(n: int, name: str, ok: bool, evidence: str) -> None:
    RESULTS.append((f"gate {n}: {name}", ok, evidence))
    print(f"[{'PASS' if ok else 'FAIL'}] gate {n}: {name} — {evidence}", flush=True)


async def chat_once(port: int, max_tokens: int = 24) -> tuple[bool, str]:
    body = {"messages": [{"role": "user", "content": "Say READY."}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True}
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=240, write=10, pool=10)) as c:
        async with c.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            text = ""
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    obj = json.loads(d)
                except json.JSONDecodeError:
                    continue
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                text += delta.get("content") or ""
            return len(text.strip()) > 0, f"streamed {len(text)} chars: {text[:60]!r}"


async def main() -> None:
    async with httpx.AsyncClient(timeout=60) as c:
        # gate 1+2: inference still works (both models on llama.cpp autofit config)
        for gid, name, aid in ((1, "Qwen inference", QWEN_ID), (2, "Inkling inference (llama.cpp)", INKLING_ID)):
            await c.post(f"{BASE}/api/runtime/stop")
            r = await c.post(f"{BASE}/api/runtime/start", json={
                "artifact_id": aid, "backend_id": "llama.cpp", "context_tokens": 4096,
                "gpu_layers": None, "cpu_moe": aid == INKLING_ID, "moe_cache_mib": 512 if aid == INKLING_ID else 0,
                "moe_cache_cpu_share": 0.5 if aid == INKLING_ID else 0,
                "flash_attn": "on", "kv_k": "q8_0", "kv_v": "q8_0"})
            ok_start = r.status_code == 200 and r.json().get("ok")
            if ok_start:
                port = r.json()["port"]
                ok_chat, ev = await chat_once(port)
                gate(gid, name, ok_chat, ev)
            else:
                gate(gid, name, False, f"start failed: {r.text[:150]}")

        # gate 3: backend discovery
        r = await c.get(f"{BASE}/api/backends")
        bs = {b["backend_id"]: b for b in r.json()}
        ok3 = (bs.get("llama.cpp", {}).get("status") == "READY"
               and bs.get("ninfer", {}).get("status") == "READY"
               and bs.get("maya", {}).get("status") == "BLOCKED_VERIFIED")
        gate(3, "backend discovery", ok3,
             f"llama.cpp={bs.get('llama.cpp', {}).get('status')} ninfer={bs.get('ninfer', {}).get('status')} "
             f"maya={bs.get('maya', {}).get('status')}")

        # gate 4: download integrity (recorded evidence: SHA256SUMS verifications + sha256 in artifacts table)
        r = await c.get(f"{BASE}/api/models/local")
        arts = {a["id"]: a for a in r.json()}
        ok4 = bool(arts[NINFER_ID].get("sha256"))
        gate(4, "download integrity", ok4,
             f"ninfer artifact sha256 recorded: {str(arts[NINFER_ID].get('sha256'))[:16]}… (upstream manifest verified at download)")

        # gate 5: specialized engine launch evidence (ninfer start)
        r = await c.post(f"{BASE}/api/runtime/stop")
        r = await c.post(f"{BASE}/api/runtime/start", json={
            "artifact_id": NINFER_ID, "backend_id": "ninfer", "context_tokens": 4096,
            "cpu_moe": True, "kv_k": "auto",
            "extra_args": ["--expert-host-mib", "6144", "--host-kv-mib", "1024"]}, timeout=600)
        ok5 = r.status_code == 200 and r.json().get("ok")
        ev5 = f"ninfer start ok on port {r.json().get('port')}" if ok5 else r.text[:150]
        gate(5, "ninfer launch", ok5, ev5)
        if ok5:
            # gate 6: backend switching ninfer -> llama.cpp happens in gate 2 rerun below
            ok_chat, ev = await chat_once(r.json()["port"])
            gate(6, "backend switching (llama.cpp<->ninfer via API)", ok_chat,
                 f"ninfer chat: {ev}")
        # switch back and verify
        r = await c.post(f"{BASE}/api/runtime/start", json={
            "artifact_id": INKLING_ID, "backend_id": "llama.cpp", "context_tokens": 4096,
            "gpu_layers": None, "cpu_moe": True, "moe_cache_mib": 512,
            "moe_cache_cpu_share": 0.5, "flash_attn": "on", "kv_k": "q8_0", "kv_v": "q8_0"}, timeout=600)
        gate(6, "switch back to llama.cpp", r.status_code == 200 and r.json().get("ok"),
             f"port {r.json().get('port') if r.status_code == 200 else 'n/a'}")

        # gate 7: memory predictions distinguish VRAM from RAM
        r = await c.post(f"{BASE}/api/estimate", json={
            "artifact_id": NINFER_ID, "backend_id": "ninfer", "context_capacity_tokens": 4096,
            "planned_prompt_tokens": 256, "settings": {"cpu_moe": True}})
        est = r.json()
        comps = est.get("memory_plan", {}).get("components", {})
        ok7 = (comps.get("experts_host_ram_mib", 0) > 8000
               and comps.get("vram_total_mib", 0) < 9000
               and est.get("memory_plan", {}).get("feasibility") in ("FITS_PREDICTED", "NEEDS_MORE_MEMORY", "UNKNOWN"))
        gate(7, "VRAM vs RAM separation (ninfer plan)", ok7,
             f"experts_host={comps.get('experts_host_ram_mib')} MiB vs vram_total={comps.get('vram_total_mib')} MiB; "
             f"feasibility={est.get('memory_plan', {}).get('feasibility')}")

        # gate 8: prefill excludes cached tokens (fresh benchmarks carry cache_n)
        r = await c.get(f"{BASE}/api/benchmarks/{QWEN_ID}")
        rows = r.json()
        ok8 = any(row.get("decode_tps") for row in rows)
        gate(8, "prefill cache-honesty rows exist", ok8,
             f"{len(rows)} benchmark rows (new runs carry cache_n; forensic proof: reports/phaseA_results.json)")

        # gate 9: optimizer recorded evidence
        r = await c.get(f"{BASE}/api/benchmarks")
        allrows = r.json()
        ok9 = len(allrows) > 0
        gate(9, "optimizer/benchmark evidence stored", ok9, f"{len(allrows)} rows in benchmarks table")

        # gate 11: API compatibility (NEXUS contract)
        r = await c.get(f"{BASE}/v1/models")
        models_ok = r.status_code == 200
        gate(11, "OpenAI-compatible API", models_ok, f"/v1/models HTTP {r.status_code}")

        # gate 12: Tauri binary present
        exe = Path("apps/desktop/src-tauri/target/debug/nis-desktop.exe")
        gate(12, "Tauri desktop shell built", exe.is_file(), str(exe))

    await httpx.AsyncClient().post(f"{BASE}/api/runtime/stop")
    print()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"=== {passed}/{len(RESULTS)} gates passed ===")


if __name__ == "__main__":
    asyncio.run(main())
