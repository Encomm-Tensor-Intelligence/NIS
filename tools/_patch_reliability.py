"""One-shot patch: planner None-regime handling + test wiring fixes (temporary tool)."""
import io

# (a) planner: handle the None regime number honestly.
p = "services/performance/memory_plan.py"
s = io.open(p, encoding="utf-8").read()
old = '''    mc = measured_cliff if _cliff_matches(measured_cliff, build, context_tokens) else None
    if mc:
        below = bool(ubatch) and ubatch <= int(mc["below_ubatch"])
        mib = float(mc["below_compute_mib"] if below else mc["above_compute_mib"])
        return {"applies": not below, "mib": mib, "build": build, "path": state,
                "evidence": EVIDENCE_MEASURED_LOCAL,
                "provenance": (f"MEASURED LOCAL(allocation probe on this computer: compute "
                               f"{float(mc['above_compute_mib']):.0f} MiB at ub {mc['above_ubatch']} vs "
                               f"{float(mc['below_compute_mib']):.0f} MiB at ub {mc['below_ubatch']}, "
                               f"{mc.get('probe_loads', '?')} loads; context {mc['context_tokens']})"),
                "prefill_penalty": None if below else
                    "this microbatch is on the high-allocation side of the measured cliff"}'''
new = '''    mc = measured_cliff if _cliff_matches(measured_cliff, build, context_tokens) else None
    if mc:
        below = bool(ubatch) and ubatch <= int(mc["below_ubatch"])
        mib = mc.get("below_compute_mib") if below else mc.get("above_compute_mib")
        note = None
        if mib is None:
            # The high side failed to allocate (OOM): no number exists there. Charge the
            # nearest measured point and say plainly what the number is.
            pts = [p for p in (mc.get("points") or []) if p.get("compute_mib") is not None]
            if not pts:
                mc = None                      # nothing usable; fall through to the predicted model
            else:
                nearest = min(pts, key=lambda p: abs(p["ubatch"] - (ubatch or 0)))
                mib = float(nearest["compute_mib"])
                note = (f"microbatch {mc['above_ubatch']} failed to allocate on this machine, so the "
                        f"high side has no measured size; the nearest measured point "
                        f"(ub {nearest['ubatch']}: {mib:.0f} MiB) is charged until a load reports this "
                        "configuration's real reservation")
        if mc:
            if mc.get("above_compute_mib") is not None:
                numbers = (f"compute {float(mc['above_compute_mib']):.0f} MiB at ub {mc['above_ubatch']} vs "
                           f"{float(mc['below_compute_mib']):.0f} MiB at ub {mc['below_ubatch']}, ")
            else:
                numbers = f"ub {mc['below_ubatch']} loaded at {float(mc['below_compute_mib']):.0f} MiB, "
            prov = ("MEASURED LOCAL(allocation probe on this computer: " + numbers
                    + f"{mc.get('probe_loads', '?')} loads; context {mc['context_tokens']})")
            return {"applies": not below, "mib": mib, "build": build, "path": state,
                    "evidence": EVIDENCE_MEASURED_LOCAL, "provenance": prov,
                    "prefill_penalty": note if note else (None if below else
                        "this microbatch is on the high-allocation side of the measured cliff")}'''
assert old in s, "planner anchor missing"
s = s.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("planner patched")

# (b) test stub: wire cancellation through the tuner object.
p2 = "tests/unit/test_alloc_evidence_identity.py"
s2 = io.open(p2, encoding="utf-8").read()
old2 = '''    state = {"last": None, "loads": 0, "cancel_after": None}

    class Runtime:
        async def start(self, cfg, **kw):
            state["loads"] += 1
            state["last"] = cfg
            if state["cancel_after"] and state["loads"] >= state["cancel_after"]:
                state["cancel"] = True
            result = start_results.get(cfg.ubatch, {"ok": True})
            return result
        async def stop(self):
            pass'''
new2 = '''    state = {"last": None, "loads": 0, "cancel_after": None, "tuner": None}

    class Runtime:
        async def start(self, cfg, **kw):
            state["loads"] += 1
            state["last"] = cfg
            t = state.get("tuner")
            if t is not None and state["cancel_after"] and state["loads"] >= state["cancel_after"]:
                t.cancel = True                # the user cancels mid-probe
            result = start_results.get(cfg.ubatch, {"ok": True})
            return result
        async def stop(self):
            pass'''
assert old2 in s2, "stub anchor missing"
s2 = s2.replace(old2, new2, 1)

old3 = '''    tuner = AutoTuner(None, Runtime(), adapter, FakeDb(), "m.gguf", "a", True)
    tuner.owner = "job"
    tuner.state = state
    tuner._probe_gg = None
    return tuner, stored, state'''
new3 = '''    tuner = AutoTuner(None, Runtime(), adapter, FakeDb(), "m.gguf", "a", True)
    tuner.owner = "job"
    tuner.state = state
    state["tuner"] = tuner
    return tuner, stored, state'''
assert old3 in s2, "tuner anchor missing"
s2 = s2.replace(old3, new3, 1)

# (c) rewrite the hint test completely (record with boundary 20; recording runtime).
start = s2.index("def test_related_family_hint_moves_the_first_probe(monkeypatch):")
end = s2.index("def test_exact_evidence_reuse_performs_zero_loads(monkeypatch):")
hint_test = '''def test_related_family_hint_moves_the_first_probe(monkeypatch):
    """A related family's discovered boundary is used exactly once: to start THIS family's
    probe at the hinted size instead of the predicted default."""
    from tests.unit.synthetic import inkling_like_model
    tuner, stored, state = _probe_env(
        monkeypatch, start_results={},
        placement_by_ub={20: {"complete": True, "compute_device_mib": 61.0}})
    seen: list[int] = []

    class RecordingRuntime:
        async def start(self, cfg, **kw):
            seen.append(cfg.ubatch)
            state["last"] = cfg
            tuner.cancel = True            # one probe proves the hint was used; then stop
            return {"ok": True}
        async def stop(self):
            pass
    tuner.runtime = RecordingRuntime()

    from services.performance import alloc_evidence as ae2
    related_dims = _family(cpu_moe=False)
    rec = _evidence_record(related_dims)
    rec["cliff"] = {"above_ubatch": 40, "above_compute_mib": 7300.0,
                    "below_ubatch": 20, "below_compute_mib": 61.0}
    stored[ae2.exact_key(related_dims)] = rec
    import asyncio
    asyncio.run(tuner._allocation_probe(inkling_like_model(), 4096))
    assert seen and seen[0] == 20, f"the hint must start the probe at ub 20, started at {seen}"


'''
s2 = s2[:start] + hint_test + s2[end:]
io.open(p2, "w", encoding="utf-8").write(s2)
print("tests patched")
