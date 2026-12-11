"""Verify restart decomposition and full-stream correction from frame scores."""

import json
from math import log10
from statistics import mean

import numpy as np

from replay import DATA, summarize


ENDPOINTS = ("state", "cold_start", "restart_gain")
RESTART_METRICS = ("mae", "psnr", "temporal")


def read(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def restart_summary(values, expected):
    for endpoint, column in zip(ENDPOINTS, np.asarray(values).T, strict=True):
        stat = summarize(column, seed=812301)
        target = expected[endpoint]
        compare([stat["mean"], *stat["ci95"]], [target["mean"], target["low"], target["high"]])
        assert stat["positive"] == target["positive"]
        assert np.count_nonzero(column < 0) == target["negative"]


def verify_restart():
    record = read("restart")
    results = record["results"]
    cohorts = {}
    for condition, works in record["scores"].items():
        cohorts[condition] = rows = {}
        for title, arms in works.items():
            keep, donor, restart = (np.asarray(arms[name]) for name in ("keep", "swap", "restart"))
            scale = [1, -1, 1]
            rows[title] = np.array([(keep - donor).mean(0), (restart - donor).mean(0),
                                    (keep - restart).mean(0)]) * scale
        expected = results["conditions"][condition]
        values = np.asarray(list(rows.values()))
        assert len(values) == expected["n"]
        assert np.count_nonzero((values[:, 0, 0] > 0) & (values[:, 2, 0] < 0)) == (
            expected["state_harm_restart_hurts"]
        )
        for i, metric in enumerate(RESTART_METRICS):
            restart_summary(values[:, :, i], expected[metric])
    for dataset, expected in results["qp36_minus_qp24"].items():
        mild, coarse = (cohorts[f"{dataset}/{qp}"] for qp in (24, 36))
        assert mild.keys() == coarse.keys()
        restart_summary([coarse[key][:, 0] - mild[key][:, 0] for key in sorted(mild)], expected)
    print(f"restart: {len(cohorts)} cohorts and {len(results['qp36_minus_qp24'])} matched QP contrasts verified")


def verify_ugc():
    record = read("ugc_full")
    scores, bootstrap = record["scores"], record["bootstrap"]
    n_frames = sum(map(len, scores.values()))
    assert n_frames == record["frames"]
    metrics = ("mae", "psnr", "temporal", "lpips")
    gains = {metric: [] for metric in metrics}
    for work in scores.values():
        baseline, corrected = zip(*work, strict=True)
        for index, metric in enumerate(metrics):
            a, b = (mean(row[index] for row in arm if row[index] is not None)
                    for arm in (baseline, corrected))
            if metric == "psnr":
                a, b = (-10 * log10(max(x / 255**2, 1e-15)) for x in (a, b))
                gains[metric].append(b - a)
            else:
                gains[metric].append(a - b)
    for metric, values in gains.items():
        stat = summarize(np.array(values), **bootstrap)
        expected = record["expected"][metric]
        compare([stat["mean"], *stat["ci95"]],
                [expected["mean"], expected["ci_low"], expected["ci_high"]])
        assert stat["positive"] == expected["positive"]
        assert np.count_nonzero(np.asarray(values) < 0) == expected["negative"]
    print(f"ugc_full: four metrics verified across {len(scores)} works and {n_frames:,} frames")


if __name__ == "__main__":
    verify_restart()
    verify_ugc()

