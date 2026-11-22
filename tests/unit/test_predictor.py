"""Unit tests: predictor interpolation/extrapolation boundaries + memory plan provenance."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..")))

from services.performance.predictor import predict, _interp


def test_interp_inside_domain_is_interpolated():
    got = _interp([1000, 8000], [300, 100], 4000)
    assert got is not None
    v, cls = got
    assert cls == "interpolated"
    assert 100 < v < 300


def test_interp_at_measured_point_is_measured():
    v, cls = _interp([1000, 8000], [300, 100], 8000)
    assert cls == "measured" and v == 100


def test_interp_far_outside_returns_none():
    assert _interp([1000, 8000], [300, 100], 1_000_000) is None


def test_interp_one_step_outside_is_extrapolated_flagged():
    got = _interp([1000, 8000], [300, 100], 12000)
    assert got is not None
    _, cls = got
    assert "extrapolated" in cls


def test_predict_null_when_no_rows():
    assert predict("prompt_tokens", 1024, []) is None


def test_predict_rows_with_errors_are_dropped():
    rows = [
        {"prompt_tokens": 1024, "decode_tps": 250, "prefill_tps": 90000, "ttft_ms": 300, "error": "boom"},
        {"prompt_tokens": 4096, "decode_tps": 200, "prefill_tps": 80000, "ttft_ms": 500},
    ]
    # request within the domain of the single valid row
    out = predict("prompt_tokens", 4096, rows)
    assert out is not None
    assert out["decode_tps"]["value"] == 200
    assert out["decode_tps"]["provenance"] == "measured"


def test_predict_far_outside_domain_is_null_not_guessed():
    rows = [{"prompt_tokens": 4096, "decode_tps": 200, "prefill_tps": 80000, "ttft_ms": 500}]
    out = predict("prompt_tokens", 1024, rows)
    assert out is not None
    # 1024 < 2048 (half of 4096) — outside conservative one-step extrapolation rule
    assert out["decode_tps"]["value"] is None


def test_predict_unavailable_metric_is_null_not_zero():
    rows = [{"prompt_tokens": 1024, "decode_tps": 250, "prefill_tps": None, "ttft_ms": 300}]
    out = predict("prompt_tokens", 1024, rows)
    assert out["prefill_tps"]["value"] is None
    assert out["prefill_tps"]["provenance"] == "unavailable"
