"""Prediction validation: how wrong are pre-download predictions, measured on data they
did not see for that model?

A prediction that was "calibrated" with a measurement of the very model it predicts
shows interpolation around a known point, not prediction accuracy. So the evaluation here
is held out by model: the reference set used to predict a measurement never contains any
measurement of the same model — therefore never the target measurement itself. The
same-model figure is reported beside it for contrast only.

Nothing in this module invents accuracy. Where there is too little measured data for a
figure, the report says so (``status: "INSUFFICIENT_DATA"``) and gives the counts.

Observations come from the benchmark database: rows exist only for runs that completed on
this computer, with the configuration that was actually launched.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..models.architecture import classify_gguf
from ..models.gguf import GgufError, read_metadata_shards
from . import costmodel as cm
from . import preflight as pf
from .memory_plan import memory_plan

# At least this many held-out observations are needed before an error figure is reported ...
MIN_OBSERVATIONS = 5
# ... and this many distinct models before anything can be said about generalizing across models.
MIN_MODELS = 3


@dataclass
class Observation:
    """One real run: what was measured, on what, and how the server was configured."""
    id: str
    artifact_id: str | None
    hardware_fingerprint: str | None
    architecture: str | None
    model_id: str | None                 # identity of the model file (its hash, or its path)
    model_label: str
    quant: str | None
    backend_id: str
    backend_build: str | None
    workload: dict[str, Any]             # prompt / output tokens requested
    context_capacity: int | None         # context the server was started with
    filled_context: int | None           # tokens actually in the context when decode was measured
    placement: dict[str, Any]            # the settings that were launched
    decode_tps: float
    prefill_tps: float | None
    peak_vram_mib: float | None
    peak_ram_mib: float | None
    facts: dict[str, Any] = field(default_factory=dict)   # from the model's header; not part of the public view
    placement_view: dict[str, Any] = field(default_factory=dict)   # as the planner sees the launched placement

    def identity(self) -> tuple:
        """Which model on which hardware: the unit that is held out."""
        return (self.hardware_fingerprint, self.model_id)


def observation_from_row(row: dict[str, Any], artifact: dict[str, Any]) -> Observation | None:
    """Build an observation from a benchmark row; None when the row cannot be interpreted."""
    try:
        decode = float(row["decode_tps"])
    except (KeyError, TypeError, ValueError):
        return None
    config = json.loads(row.get("config_json") or "{}")
    workload = json.loads(row.get("workload_json") or "{}")
    requested = workload.get("requested") if isinstance(workload.get("requested"), dict) else {}
    filled = workload.get("filled_context_start")
    if filled is None:
        filled = workload.get("prompt_tokens") or row.get("prompt_tokens")
    return Observation(
        id=str(row.get("id")), artifact_id=row.get("artifact_id"),
        hardware_fingerprint=row.get("hardware_fingerprint"),
        architecture=artifact.get("arch"), model_id=artifact.get("sha256") or artifact.get("local_path"),
        model_label=artifact.get("file_name") or f"benchmark {row.get('id')}",
        quant=artifact.get("quant"), backend_id=row.get("backend_id") or "llama.cpp",
        backend_build=row.get("backend_build"),
        workload={"prompt_tokens": requested.get("prompt_tokens", row.get("prompt_tokens")),
                  "output_tokens": requested.get("output_tokens", row.get("output_tokens"))},
        context_capacity=config.get("context_tokens"), filled_context=filled,
        placement=config, decode_tps=decode, prefill_tps=row.get("prefill_tps"),
        peak_vram_mib=row.get("peak_vram_mib"), peak_ram_mib=row.get("peak_ram_mib"))


def observation_public(obs: Observation) -> dict[str, Any]:
    out = asdict(obs)
    out.pop("facts", None)
    out.pop("placement_view", None)
    return out


def load_observations(db, fingerprint: str | None = None,
                      identity_check: Callable[[dict[str, Any]], str | None] | None = None) -> dict[str, Any]:
    """Verified runs made on this hardware.

    Rows recorded with the current hardware fingerprint qualify directly. Older rows
    without one qualify only when the model's evidence identity (which embeds the
    hardware) still matches, through ``identity_check``; otherwise they are left out,
    because a run on other hardware is not evidence about this computer.
    """
    rows = db.query(
        "SELECT b.id, b.artifact_id, b.backend_id, b.backend_build, b.config_json, b.workload_json, b.decode_tps, "
        "b.prefill_tps, b.prompt_tokens, b.output_tokens, b.peak_vram_mib, b.peak_ram_mib, b.fingerprint, "
        "b.hardware_fingerprint, a.local_path, a.file_name, a.sha256, a.quant, a.arch, a.size_bytes "
        "FROM benchmarks b JOIN model_artifacts a ON a.id=b.artifact_id "
        "WHERE b.quality_ok=1 AND b.error IS NULL AND b.decode_tps IS NOT NULL AND b.backend_id='llama.cpp'")
    out: list[Observation] = []
    skipped = {"other_hardware": 0, "identity_not_confirmed": 0, "model_file_missing": 0, "unreadable": 0}
    for row in rows:
        if row.get("hardware_fingerprint"):
            if fingerprint and row["hardware_fingerprint"] != fingerprint:
                skipped["other_hardware"] += 1
                continue
        elif (not fingerprint or not row.get("fingerprint") or identity_check is None
              or identity_check(row) != row["fingerprint"]):
            skipped["identity_not_confirmed"] += 1
            continue
        else:
            row["hardware_fingerprint"] = fingerprint
        obs = observation_from_row(row, row)
        if obs is None:
            skipped["unreadable"] += 1
            continue
        if not row.get("local_path") or not Path(row["local_path"]).is_file():
            skipped["model_file_missing"] += 1
            continue
        out.append(obs)
    return {"observations": out, "skipped": skipped}


# --------------------------------------------------------------------------- prediction
def placement_of(obs: Observation, gg) -> dict[str, Any]:
    """The launched placement as the planner sees it."""
    config = obs.placement
    gpu_layers = config.get("gpu_layers", 999)
    plan = memory_plan(gg, {**config, "gpu_layers": gpu_layers}, None, None, None, gpu_layers=gpu_layers)
    return {**plan["summary"]["weight_placement"], "kv_bytes_per_token": plan["components"].get("kv_bytes_per_token")}


def reference_from(obs: Observation) -> pf.Ref:
    """An observation as a calibration reference for the cost model."""
    return pf.Ref(obs.facts, obs.placement_view, use_gpu=obs.placement.get("gpu_layers", 999) != 0,
                  cache_mib=(obs.placement.get("moe_cache_mib") or 0) if obs.placement.get("cpu_moe") else 0.0,
                  decode_tps=obs.decode_tps, prefill_tps=obs.prefill_tps,
                  prompt_tokens=obs.filled_context or obs.workload.get("prompt_tokens") or 1024,
                  label=f"{obs.model_label} ({obs.quant or 'quant unknown'})", source="benchmark row (held out)")


def predict_for(obs: Observation, gg, refs: list[pf.Ref], lim: dict[str, Any]) -> dict[str, Any]:
    """The production predictor applied to one observation: analytical always, calibrated
    when the (held-out) reference set has something comparable."""
    placement = placement_of(obs, gg)
    use_gpu = obs.placement.get("gpu_layers", 999) != 0
    cache = (obs.placement.get("moe_cache_mib") or 0) if obs.placement.get("cpu_moe") else 0.0
    occupancy = obs.filled_context or obs.workload.get("prompt_tokens") or 1024
    facts = pf.cost_facts(obs.facts)
    dec = cm.decode_seconds(facts, placement, occupancy, lim, use_gpu=use_gpu, cache_mib=cache)
    pre = cm.prefill_seconds(facts, placement, occupancy, lim, use_gpu=use_gpu)
    out: dict[str, Any] = {"analytic": {
        "decode": cm.band_from_seconds(dec["seconds"]),
        "prefill": cm.band_from_seconds([s / occupancy if s is not None else None for s in pre["seconds"]])}}
    if refs:
        cal = pf.calibrate(obs.facts, placement, use_gpu, cache, occupancy, refs, lim)
        if cal.get("decode"):
            out["calibrated"] = {"decode": cal["decode"], "prefill": cal.get("prefill"),
                                 "basis": cal["basis"], "low_confidence": cal["low_confidence"]}
    return out


# --------------------------------------------------------------------------- evaluation
def _ape(estimate: float | None, measured: float) -> float | None:
    return abs(estimate - measured) / measured if estimate else None


def _summary(errors: list[float]) -> dict[str, Any]:
    if not errors:
        return {"n": 0, "median_ape_pct": None, "mean_ape_pct": None, "p90_ape_pct": None}
    ordered = sorted(errors)
    return {"n": len(errors), "median_ape_pct": round(100 * statistics.median(ordered), 1),
            "mean_ape_pct": round(100 * statistics.fmean(ordered), 1),
            "p90_ape_pct": round(100 * ordered[int(round(0.9 * (len(ordered) - 1)))], 1)}


def validate(db, lim: dict[str, Any] | None = None, *, fingerprint: str | None = None,
             identity_check: Callable[[dict[str, Any]], str | None] | None = None,
             predict: Callable[..., dict[str, Any]] | None = None,
             hardware: dict[str, Any] | None = None,
             arch_support: Callable[[str | None], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Held-out evaluation of the predictor on this computer's verified runs.

    Each measurement is predicted from other models' measurements on this hardware only.
    ``predict`` is injectable so the arithmetic can be tested independently of the model.
    ``hardware`` is the planner's view of this computer; when given, every model that ran
    here is also put through the planner to count false NOT SUPPORTED verdicts.
    """
    lim = lim or cm.limits(hardware or {})
    predict = predict or (lambda obs, gg, refs: predict_for(obs, gg, refs, lim))
    loaded = load_observations(db, fingerprint, identity_check)
    obs: list[Observation] = loaded["observations"]
    report: dict[str, Any] = {
        "stage": "VALIDATION",
        "method": "leave-one-model-out: each measurement is predicted only from other models' measurements "
                  "on this hardware; the target measurement and its model are excluded",
        "thresholds": {"min_observations": MIN_OBSERVATIONS, "min_models": MIN_MODELS},
    }
    # Read each model's header once and drop runs whose model is no longer readable.
    headers: dict[str, Any] = {}
    kept: list[Observation] = []
    for o in obs:
        path = o.model_id if (o.model_id or "").lower().endswith(".gguf") else None
        if path is None:
            row = db.query("SELECT local_path FROM model_artifacts WHERE sha256=? OR id=? LIMIT 1",
                           (o.model_id, o.artifact_id))
            path = row[0]["local_path"] if row else None
        if not path or not Path(path).is_file():
            continue
        if path not in headers:
            try:
                headers[path] = read_metadata_shards(path)
            except (GgufError, OSError):
                headers[path] = None
        gg = headers[path]
        if gg is None:
            continue
        o.facts = classify_gguf(gg)
        o.placement_view = placement_of(o, gg)
        kept.append(o)
        headers[o.id] = gg
    obs = kept
    skipped = dict(loaded["skipped"])
    skipped["model_unreadable"] = len(loaded["observations"]) - len(obs)
    models = len({o.model_id for o in obs})
    report["counts"] = {"observations": len(obs), "models": models,
                        "architectures": len({o.architecture for o in obs}),
                        "hardware": len({o.hardware_fingerprint for o in obs}), "skipped": skipped}
    if not obs:
        report.update(status="INSUFFICIENT_DATA", metrics={}, rows=[])
        report["statement"] = ("No verified run is recorded on this computer yet, so prediction accuracy cannot "
                               "be measured. Run Auto Optimize on a model to add the first observation.")
        return report

    rows: list[dict[str, Any]] = []
    held: dict[str, list[float]] = {"decode": [], "prefill": []}
    same: dict[str, list[float]] = {"decode": [], "prefill": []}
    analytic: dict[str, list[float]] = {"decode": [], "prefill": []}
    covered = {"inside": 0, "total": 0}
    false_unsupported: list[str] = []
    errors: list[dict[str, Any]] = []
    scored_models = set()
    evaluated_placements = 0
    for target in obs:
        gg = headers[target.id]
        others = [reference_from(o) for o in obs if o.model_id != target.model_id
                  and o.hardware_fingerprint == target.hardware_fingerprint]
        own = [reference_from(o) for o in obs if o.identity() == target.identity() and o.id != target.id]
        try:
            out = predict(target, gg, others)
            out_same = predict(target, gg, own) if own else {}
            verdict = None
            if hardware and arch_support:
                verdict = pf.analyze(gg, target.facts, target.context_capacity or 4096, hardware, lim,
                                     arch_support=arch_support(target.facts.get("arch")), backend_available=True
                                     )["verdict"]
        except (KeyError, ValueError, GgufError, TypeError, IndexError, ZeroDivisionError, AttributeError) as e:
            # A run the predictor cannot evaluate is reported, never dropped silently.
            errors.append({"observation_id": target.id, "model": target.model_label,
                           "error": f"{type(e).__name__}: {e}"})
            continue
        if verdict:
            evaluated_placements += 1
        if verdict and verdict.get("verdict") == "NOT SUPPORTED":
            false_unsupported.append(target.model_label)        # it ran here: the verdict is wrong
        for metric, measured in (("decode", target.decode_tps), ("prefill", target.prefill_tps)):
            if not measured or measured <= 0:
                continue
            for kind, est in (("calibrated", out.get("calibrated")), ("analytic", out["analytic"])):
                band = (est or {}).get(metric)
                if not band or band.get("value") is None:
                    continue
                err = _ape(band["value"], measured)
                inside = None
                if band.get("low") is not None and band.get("high") is not None:
                    inside = band["low"] <= measured <= band["high"]
                rows.append({"observation_id": target.id, "model": target.model_label, "metric": metric,
                             "estimator": kind, "held_out": True, "estimate": band["value"], "measured": measured,
                             "ape_pct": round(100 * err, 1) if err is not None else None, "within_interval": inside,
                             "low_confidence": (est or {}).get("low_confidence")})
                if err is None:
                    continue
                if kind == "analytic":
                    analytic[metric].append(err)
                else:
                    held[metric].append(err)
                    if metric == "decode":
                        scored_models.add(target.model_id)
                    if inside is not None:
                        covered["total"] += 1
                        covered["inside"] += inside
            band = (out_same.get("calibrated") or {}).get(metric)
            if band and band.get("value"):
                err = _ape(band["value"], measured)
                if err is not None:
                    same[metric].append(err)
                    rows.append({"observation_id": target.id, "model": target.model_label, "metric": metric,
                                 "estimator": "calibrated-same-model", "held_out": False, "estimate": band["value"],
                                 "measured": measured, "ape_pct": round(100 * err, 1)})

    failed_runs = db.query("SELECT COUNT(*) AS n FROM benchmarks WHERE error IS NOT NULL")[0]["n"]
    report["evaluation_errors"] = errors
    report["metrics"] = {
        "held_out_calibrated": {m: _summary(v) for m, v in held.items()},
        "same_model_calibrated": {m: _summary(v) for m, v in same.items()},
        "analytical": {m: _summary(v) for m, v in analytic.items()},
        "interval_coverage": {"n": covered["total"],
                              "share": round(covered["inside"] / covered["total"], 2) if covered["total"] else None,
                              "note": "share of measurements inside the predicted low-high band; the band is a "
                                      "plausible range, never a guaranteed bound"},
        "memory_feasibility": {
            "false_unsupported": len(false_unsupported), "false_unsupported_models": sorted(set(false_unsupported)),
            "evaluated": evaluated_placements,
            "note": ("every observation is a run that succeeded here, so a NOT SUPPORTED verdict for one is a "
                     "false unsupported" if hardware else "not evaluated: no hardware view was given"),
            "failed_runs_on_record": failed_runs,
            "false_fits": None,
            "false_fits_note": "not measurable yet: failed runs are not linked to the prediction made for them"},
    }
    enough = len(held["decode"]) >= MIN_OBSERVATIONS and len(scored_models) >= MIN_MODELS
    report["status"] = "MEASURED" if enough else "INSUFFICIENT_DATA"
    report["cross_model"] = ({"status": "MEASURED", **{m: report["metrics"]["held_out_calibrated"][m] for m in held}}
                             if enough else {"status": "INSUFFICIENT_DATA",
                                             "need": f"at least {MIN_MODELS} distinct models and {MIN_OBSERVATIONS} runs",
                                             "have": f"{len(scored_models)} model(s), {len(held['decode'])} scored run(s)"})
    hw_count = report["counts"]["hardware"]
    report["cross_hardware"] = {"status": "INSUFFICIENT_DATA",
                                "hardware_fingerprints": hw_count,
                                "note": "validation is per computer; cross-hardware generalization cannot be "
                                        "claimed from one machine's runs"}
    report["rows"] = rows
    report["observations"] = [observation_public(o) for o in obs]
    report["statement"] = (
        "Prediction accuracy cannot be measured yet: too few held-out decode predictions "
        f"({len(held['decode'])} scored runs of {len(scored_models)} models; "
        f"{MIN_OBSERVATIONS} runs of {MIN_MODELS} models are needed). "
        "Run Auto Optimize on more models to measure it." if not enough else
        f"On {len(held['decode'])} scored runs of {len(scored_models)} models the median decode prediction error was "
        f"{report['metrics']['held_out_calibrated']['decode']['median_ape_pct']} %. Predicted bands are "
        "plausible ranges, not guaranteed bounds.")
    return report
