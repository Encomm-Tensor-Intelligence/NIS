"""Calibrated performance predictor.

Only returns numbers when calibration data exists. Interpolation between
measured points uses piecewise-linear fits; outside the measured domain a value
is returned only within one step of the edge and is flagged as an extrapolation
with low confidence. No calibration => nulls (spec A6).

Every prediction carries: a provenance class, the measured domain it rests on,
the observed range of the underlying measurements, and — where the repeats'
own spread was recorded — a low/high band.

Lengths are the engine's own token counts, and a request within NEAR_REL of a
measured length is answered with that measurement.
"""
from __future__ import annotations

import statistics
from typing import Any

METRICS = ("decode_tps", "prefill_tps", "ttft_ms")
_SPREAD = {"decode_tps": ("p10_decode", "p90_decode"), "prefill_tps": ("p10_prefill", "p90_prefill"),
           "ttft_ms": ("p10_ttft_ms", "p90_ttft_ms")}

# A request this close to a measured length counts as that length. The engine counts the prompt
# tokens itself, so a "1024-token" prompt is really measured at, say, 1013; a 3 % difference in
# prompt length is smaller than run-to-run noise, and refusing it would leave a model with one
# measured point ("measured" at exactly 1013, "cannot be predicted" everywhere else).
NEAR_REL, NEAR_ABS = 0.03, 16


def _near(x: float, x0: float) -> bool:
    return abs(x - x0) <= max(NEAR_ABS, NEAR_REL * x0)


def _interp(xs: list[float], ys: list[float], x: float) -> tuple[float, str] | None:
    """Piecewise linear on sorted (xs, ys). Returns (value, provenance_class)."""
    groups: dict[float, list[float]] = {}
    for length, value in zip(xs, ys):
        groups.setdefault(length, []).append(value)
    pts = sorted((length, statistics.median(group)) for length, group in groups.items())
    xs2 = [p[0] for p in pts]
    ys2 = [p[1] for p in pts]
    if x < xs2[0] or x > xs2[-1]:
        if _near(x, xs2[0]):
            return (ys2[0], "measured")
        if _near(x, xs2[-1]):
            return (ys2[-1], "measured")
        # extrapolate only one step beyond domain, flag it
        if len(xs2) >= 2 and (xs2[0] * 0.5) <= x <= xs2[-1] * 2.0:
            (x1, y1), (x2, y2) = (pts[0], pts[1]) if x < xs2[0] else (pts[-2], pts[-1])
            if x2 == x1:
                return None
            slope = (y2 - y1) / (x2 - x1)
            return (max(y2 + slope * (x - x2), 0.0), "extrapolated-low-confidence")
        return None
    for i in range(len(xs2) - 1):
        if xs2[i] <= x <= xs2[i + 1]:
            if x in (xs2[i], xs2[i + 1]):
                return (ys2[i] if x == xs2[i] else ys2[i + 1], "measured")
            if xs2[i + 1] == xs2[i]:
                return (ys2[i], "measured")
            f = (x - xs2[i]) / (xs2[i + 1] - xs2[i])
            return (ys2[i] + f * (ys2[i + 1] - ys2[i]), "interpolated")
    return (ys2[-1], "measured")


def predict(config_key: str, x: float, benchmark_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """benchmark_rows: dicts with config_key value (ctx or prompt tokens), prefill_tps,
    decode_tps, ttft_ms, optional p10/p90 spreads. Returns prediction dict or None."""
    # A row informs a metric when it has that metric; a missing decode value must not hide a
    # perfectly good prefill measurement.
    rows = [r for r in benchmark_rows if r.get(config_key) is not None and not r.get("error")]
    if len(rows) < 1 or not any(r.get(m) is not None for r in rows for m in METRICS):
        return None
    out: dict[str, Any] = {}
    for metric in METRICS:
        usable = [r for r in rows if r.get(metric) is not None]
        if not usable:
            out[metric] = {"value": None, "provenance": "unavailable"}
            continue
        xs_m = [float(r[config_key]) for r in usable]
        ys = [float(r[metric]) for r in usable]
        got = _interp(xs_m, ys, float(x))
        if got is None:
            out[metric] = {"value": None, "provenance": "unavailable(out-of-domain)",
                           "domain": [min(xs_m), max(xs_m)]}
            continue
        v, cls = got
        entry: dict[str, Any] = {
            "value": round(v, 2),
            "provenance": cls,
            "domain": [min(xs_m), max(xs_m)],
            "observed_range": [round(min(ys), 2), round(max(ys), 2)],
            "points": len(usable),
        }
        # Uncertainty band from the repeats' own recorded spread, when every point has it.
        low_key, high_key = _SPREAD[metric]
        lows = [r.get(low_key) for r in usable]
        highs = [r.get(high_key) for r in usable]
        if all(isinstance(b, (int, float)) for b in lows + highs):
            gl = _interp(xs_m, [float(b) for b in lows], float(x))
            gh = _interp(xs_m, [float(b) for b in highs], float(x))
            if gl and gh:
                lo, hi = min(gl[0], v), max(gh[0], v)
                entry["range"] = [round(lo, 2), round(hi, 2)]
                entry["spread_pct"] = round(100.0 * (hi - lo) / v, 1) if v else None
        if cls.startswith("extrapolated"):
            entry["low_confidence"] = True
        out[metric] = entry
    return out
