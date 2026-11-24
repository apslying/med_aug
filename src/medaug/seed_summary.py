"""Seed-level analysis: training-seed variance vs. the synthetic-data effect.

The patient bootstrap in eval.py captures test-sampling noise only. Here each configuration is trained with seeds 0-3;
for each seed we take the paired difference (config - baseline) on test, then summarize across seeds with mean, SD and
a t-interval (n = number of seeds). The same is done for baseline-vs-baseline seed pairs to show the size of seed noise.

Usage: python -m medaug.seed_summary  -> results/seed_summary.json
"""
import json

import numpy as np
from scipy import stats

from medaug.metrics import per_class_ap
from medaug.paths import LABELS, RESULTS, RUNS, tail_classes

SEEDS = [0, 1, 2, 3]
BASE = "run3_imb"
CONFIGS = ["run4_ours", "run4b_calib", "run7_syn25", "run7_syn50", "run8_base", "run8_lora_matched"]
# extra paired comparisons (config, reference) beyond config - BASE; ablation 3 = base SD vs LoRA generator
EXTRA_PAIRS = [("run8_base", "run8_lora_matched"), ("run8_base", "run4b_calib")]


def name(run, seed):
    return run if seed == 0 else f"{run}_s{seed}"


def load_metrics(run):
    z = np.load(RUNS / run / "preds.npz")
    ap = per_class_ap(z["test_y"], z["test_p"])
    tail = [LABELS.index(c) for c in tail_classes()]
    return {"macro_ap": float(np.nanmean(ap)), "tail4_ap": float(ap[tail].mean()),
            "per_class_ap": dict(zip(LABELS, ap.tolist()))}


def summarize(diffs):
    d = np.asarray(diffs)
    n = len(d)
    out = {"per_seed": d.tolist(), "n_seeds": n, "mean": float(d.mean())}
    if n >= 2:
        sd = float(d.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        out |= {"sd": sd, "t_ci95": [float(d.mean() - half), float(d.mean() + half)],
                "t_ci_includes_0": bool(d.mean() - half <= 0 <= d.mean() + half)}
    return out


def main():
    avail = {}
    for run in [BASE] + CONFIGS:
        for s in SEEDS:
            n = name(run, s)
            if (RUNS / n / "preds.npz").exists():
                avail[(run, s)] = load_metrics(n)
    res = {"seeds": SEEDS, "baseline": BASE,
           "note": "t-interval over per-seed paired differences (training-seed variance); per-seed bootstrap CIs "
                   "are in results/compare_*.json (test-sampling variance).",
           "per_run": {f"{r}_s{s}": v for (r, s), v in avail.items()}, "effects": {}}
    tails = tail_classes()
    for cfg, ref in [(c, BASE) for c in CONFIGS] + EXTRA_PAIRS:
        seeds = [s for s in SEEDS if (cfg, s) in avail and (ref, s) in avail]
        if not seeds:
            continue
        res["effects"][f"{cfg}_minus_{ref}"] = {
            "seeds": seeds,
            "tail4_ap": summarize([avail[(cfg, s)]["tail4_ap"] - avail[(ref, s)]["tail4_ap"] for s in seeds]),
            "macro_ap": summarize([avail[(cfg, s)]["macro_ap"] - avail[(ref, s)]["macro_ap"] for s in seeds]),
            "tail_class_ap": {c: summarize([avail[(cfg, s)]["per_class_ap"][c] - avail[(ref, s)]["per_class_ap"][c]
                                            for s in seeds]) for c in tails},
        }
    res["config_stats"] = {}
    for run in [BASE] + CONFIGS:
        vals = [avail[(run, s)] for s in SEEDS if (run, s) in avail]
        if vals:
            res["config_stats"][run] = {
                "n_seeds": len(vals),
                **{m: {"mean": float(np.mean([v[m] for v in vals])),
                       "sd": float(np.std([v[m] for v in vals], ddof=1)) if len(vals) > 1 else None}
                   for m in ("macro_ap", "tail4_ap")}}
    base = [avail[(BASE, s)] for s in SEEDS if (BASE, s) in avail]
    res["baseline_seed_spread"] = {
        "tail4_ap": {"values": [b["tail4_ap"] for b in base], "sd": float(np.std([b["tail4_ap"] for b in base], ddof=1)),
                     "range": float(np.ptp([b["tail4_ap"] for b in base]))},
        "macro_ap": {"values": [b["macro_ap"] for b in base], "sd": float(np.std([b["macro_ap"] for b in base], ddof=1)),
                     "range": float(np.ptp([b["macro_ap"] for b in base]))},
    }
    (RESULTS / "seed_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("effects", "baseline_seed_spread")}, indent=1))


if __name__ == "__main__":
    main()
