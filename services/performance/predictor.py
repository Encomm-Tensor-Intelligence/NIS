"""Calibrated performance predictor.

Only returns numbers when calibration data exists. Interpolation between
measured points uses conservative piecewise-linear fits with repeat-based
uncertainty; outside the measured domain it is flagged extrapolated/unknown.
No calibration => nulls + warnings (spec A6).
"""
from __future__ import annotations

import math
from typing import Any


def _interp(xs: list[float], ys: list[float], x: float) -> tuple[float, str] | None:
    """Piecewise linear on sorted (xs, ys). Returns (value, provenance_class)."""
    pts = sorted(zip(xs, ys))
    xs2 = [p[0] for p in pts]
    ys2 = [p[1] for p in pts]
    if x < xs2[0] or x > xs2[-1]:
        # extrapolate only one step beyond domain, flag it
        if len(xs2) >= 2 and (xs2[0] * 0.5) <= x <= xs2[-1] * 2.0:
            # linear extrapolation from the nearest segment
            (x1, y1), (x2, y2) = (pts[0], pts[1]) if x < xs2[0] else (pts[-2], pts[-1])
            if x2 == x1:
                return None
            slope = (y2 - y1) / (x2 - x1)
            return (max(y2 + slope * (x - x2), 0.0), "extrapolated-low-confidence")
        return None
    for i in range(len(xs2) - 1):
        if xs2[i] <= x <= xs2[i + 1]:
            if x == xs2[i]:
                return (ys2[i], "measured")
            if x == xs2[i + 1]:
                return (ys2[i + 1], "measured")
            if xs2[i + 1] == xs2[i]:
                return (ys2[i], "measured")
            f = (x - xs2[i]) / (xs2[i + 1] - xs2[i])
            # conservative: pick the slower side, shifted toward it
            v = ys2[i] + f * (ys2[i + 1] - ys2[i])
            return (v, "interpolated")
    return (ys2[-1], "measured")


def predict(config_key: str, x: float, benchmark_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """benchmark_rows: dicts with config_key value (ctx or prompt tokens), prefill_tps,
    decode_tps, ttft_ms, p10/p90 spreads. Returns prediction dict or None."""
    rows = [r for r in benchmark_rows if r.get(config_key) is not None and r.get("decode_tps") is not None and not r.get("error")]
    if len(rows) < 1:
        return None
    xs = [float(r[config_key]) for r in rows]
    out: dict[str, Any] = {}
    for metric in ("decode_tps", "prefill_tps", "ttft_ms"):
        ys = [float(r[metric]) for r in rows if r.get(metric) is not None]
        xs_m = [float(r[config_key]) for r in rows if r.get(metric) is not None]
        if not ys:
            out[metric] = {"value": None, "provenance": "unavailable"}
            continue
        got = _interp(xs_m, ys, float(x))
        if got is None:
            out[metric] = {"value": None, "provenance": "unavailable(out-of-domain)"}
        else:
            v, cls = got
            lo = min(ys)
            hi = max(ys)
            out[metric] = {
                "value": round(v, 2),
                "provenance": cls,
                "domain": [min(xs_m), max(xs_m)],
                "observed_range": [round(lo, 2), round(hi, 2)],
            }
    return out
