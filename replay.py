"""Replay paired switch statistics from the released frame scores."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
PANELS = ("waterloo3", "avt", "davis_avc_qp_gop", "davis_hevc_step_to_2x")
METRICS = ("mae", "psnr", "temporal", "lpips")


def summarize(values, *, seed=732895, draws=20_000):
    draws = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    sample = values[draws].mean(axis=1)
    return {
        "mean": mean(values),
        "ci95": np.percentile(sample, (2.5, 97.5)).tolist(),
        "positive": int(np.count_nonzero(values > 0)),
    }


def contrast(scores, candidate, control, windows, plan):
    old = np.array([work[control] for work in scores], dtype=float)
    new = np.array([work[candidate] for work in scores], dtype=float)
    offsets = plan["offsets"]
    spatial, temporal = (slice(offsets.index(lo), offsets.index(hi) + 1) for lo, hi in windows)
    gains = {}
    for index, metric in enumerate(METRICS):
        span = temporal if metric == "temporal" else spatial
        before = old[:, span, index].mean(axis=1)
        after = new[:, span, index].mean(axis=1)
        if metric == "psnr":
            gains[metric] = 10 * np.log10(np.maximum(before, 1e-10) / np.maximum(after, 1e-10))
        else:
            gains[metric] = before - after
    joint = int(np.count_nonzero((gains["mae"] > 0) & (gains["lpips"] > 0)))
    result = {metric: summarize(gains[metric]) for metric in METRICS}
    gate = plan["gate"]
    result["joint_wins"] = joint
    result["passes"] = bool(
        len(scores) >= plan["minimum_works"]
        and joint / len(scores) >= gate["joint_wins_fraction"]
        and result["temporal"]["ci95"][0] >= gate["temporal_ci_lower_ge"]
        and all(result[metric]["mean"] >= limit and result[metric]["ci95"][0] > gate["spatial_ci_lower_gt"]
                for metric, limit in gate["practical_means"].items())
    )
    return result


def verify(result, reference, name):
    for metric in METRICS:
        for field in ("mean", "ci95"):
            np.testing.assert_allclose(result[metric][field], reference[metric][field],
                                       atol=1e-10, rtol=0, err_msg=f"{name} {metric} {field}")
        assert result[metric]["positive"] == reference[metric]["positive"], name
    assert result["joint_wins"] == reference["joint_wins"], name
    if "passes" in reference:
        assert result["passes"] == reference["passes"], name


def replay(panel):
    record = json.loads((DATA / f"{panel}.json").read_text(encoding="utf-8"))
    plan = record["plan"]
    scores = [record["scores"][title] for title in record["titles"]]
    results = {}
    for window, checks in record["contrasts"].items():
        for check in checks:
            candidate, control = check["candidate"], check["control"]
            name = f"{window} {candidate} vs {control}"
            result = contrast(scores, candidate, control, plan["windows"][window], plan)
            verify(result, check["expected"], f"{panel} {name}")
            results[name] = result
    return {"works": len(scores), "positions": len(scores) * len(plan["offsets"]),
            "contrasts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {panel: replay(panel) for panel in (args.panel or PANELS)}
    for panel, result in report.items():
        print(f"{panel}: {len(result['contrasts'])} contrasts verified across "
              f"{result['works']} works and {result['positions']} frame positions")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

