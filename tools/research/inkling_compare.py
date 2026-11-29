"""Compare two complete blocks in the same observer mode and on identical work."""
import argparse
import json
import statistics
from pathlib import Path

from tools.research.inkling_evidence import trial_issues
from tools.research.inkling_matrix import WORKLOADS, REPEATS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def identity(root):
    session = read(root / "session.json")
    hw = session["hardware"]
    placement = read(root / "placement.json")
    if (session["mode"] not in {"profile", "timing"} or session["case"] == "ninfer-host" or placement["errors"]
            or (root / "ineligible-load.json").exists() or not read(root / "arithmetic.json")["passed"]):
        raise ValueError(f"ineligible session {root}")
    return [session[k] for k in ("mode", "block", "protocol", "workloads", "repeats", "executable_sha256", "libraries")] + [
        read(root / "artifact.json")["sha256"], placement["slots_and_context"], hw["cpu_model"],
        [(g["name"], g["driver_version"], g["vram_total_mib"]) for g in hw["gpus"]]]


def compare(left, right):
    if identity(left) != identity(right):
        raise ValueError("session identities differ")
    results = {}
    for prompt, target in WORKLOADS:
        ratios = {"prefill_tps": [], "decode_tps": [], "ttft_ms": [], "total_wall_s": []}
        excluded = []
        for rep in range(REPEATS + 1):
            path = f"p{prompt}-r{rep}"
            a, b = (read(root / path / "result.json") for root in (left, right))
            ar, br = a["result"], b["result"]
            fields = ("salt", "prompt_sha256", "filled_context_start", "output_tokens", "output_sha256")
            matched = all(ar.get(k) is not None and ar.get(k) == br.get(k) for k in fields)
            if a["trial_issues"] or b["trial_issues"] or trial_issues(ar, target) or trial_issues(br, target) or not matched:
                excluded.append(path)
            elif rep:
                for key in ratios:
                    ratios[key].append(br[key] / ar[key])
        results[prompt] = {"excluded": excluded, "accepted_for_block": not excluded,
                           "candidate_over_reference_median_ratio":
                           {k: statistics.median(v) for k, v in ratios.items()} if not excluded else None}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
