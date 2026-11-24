"""Evaluate runs on the shared real test set (thresholds tuned on val) + patient-level bootstrap CIs.

Usage: python -m medaug.eval --runs run1_raw run2_aug run3_imb run4_ours [--compare run4_ours:run3_imb] [--n-boot 1000]
Reads runs/<run>/preds.npz, writes results/<run>.json, results/summary.csv, results/compare_<a>_vs_<b>.json.
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from medaug.metrics import (best_f1_threshold, ece, f1_at, per_class_ap, per_class_auroc, reliability_curve,
                            sens_at_spec)
from medaug.paths import LABELS, PROC, RESULTS, RUNS, tail_classes


def load_preds(run):
    z = np.load(RUNS / run / "preds.npz")
    return {k: z[k] for k in z.files}


def point_metrics(z):
    tail = tail_classes()
    ap = per_class_ap(z["test_y"], z["test_p"])
    auroc = per_class_auroc(z["test_y"], z["test_p"])
    res = {
        "macro_ap": float(np.nanmean(ap)),
        "tail4_ap": float(np.mean([ap[LABELS.index(c)] for c in tail])),
        "macro_auroc": float(np.nanmean(auroc)),
        "per_class_ap": dict(zip(LABELS, ap.tolist())),
        "per_class_auroc": dict(zip(LABELS, auroc.tolist())),
        "sens_at_95spec": {},
        "f1_val_tuned": {},
        "ece": {},
    }
    for c, lab in enumerate(LABELS):
        yv, pv, yt, pt = z["val_y"][:, c], z["val_p"][:, c], z["test_y"][:, c], z["test_p"][:, c]
        if lab in tail:
            res["sens_at_95spec"][lab] = sens_at_spec(yv, pv, yt, pt)
        res["f1_val_tuned"][lab] = f1_at(yt, pt, best_f1_threshold(yv, pv))
        res["ece"][lab] = ece(yt, pt)
    res["macro_f1_val_tuned"] = float(np.mean(list(res["f1_val_tuned"].values())))
    res["macro_ece"] = float(np.mean(list(res["ece"].values())))
    res["reliability_tail"] = {lab: reliability_curve(z["test_y"][:, LABELS.index(lab)], z["test_p"][:, LABELS.index(lab)])
                               for lab in tail}
    return res


def patient_groups(test_rows):
    meta = pd.read_parquet(PROC / "meta.parquet", columns=["patient"])
    pats = meta["patient"].values[test_rows]
    _, inv = np.unique(pats, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(inv[order]) != 0, True])
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]


def _boot_chunk(seeds, groups, ys, ps):
    """ys/ps: list of per-run arrays (same rows). Returns [n_seeds, n_runs, 14] AP."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append([per_class_ap(y[idx], p[idx]) for y, p in zip(ys, ps)])
    return np.array(out)


def bootstrap_ap(runs_preds, n_boot, n_jobs, seed=0):
    test_rows = runs_preds[0]["test_rows"]
    for z in runs_preds[1:]:
        assert np.array_equal(z["test_rows"], test_rows), "runs evaluated on different test rows"
    groups = patient_groups(test_rows)
    ys = [z["test_y"] for z in runs_preds]
    ps = [z["test_p"] for z in runs_preds]
    seeds = np.arange(n_boot) + seed * 1_000_000
    chunks = np.array_split(seeds, n_jobs)
    parts = Parallel(n_jobs=n_jobs)(delayed(_boot_chunk)(c, groups, ys, ps) for c in chunks if len(c))
    return np.concatenate(parts), len(groups)  # [n_boot, n_runs, 14]


def ci(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="pairs a:b (difference a - b)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()
    tail_idx = [LABELS.index(c) for c in tail_classes()]

    preds = {r: load_preds(r) for r in args.runs}
    boot, n_pat = bootstrap_ap(list(preds.values()), args.n_boot, args.n_jobs)
    rows = []
    for k, (run, z) in enumerate(preds.items()):
        res = point_metrics(z)
        b = boot[:, k]
        res["bootstrap"] = {"n_boot": args.n_boot, "unit": "patient", "n_patients": n_pat,
                            "macro_ap_ci95": ci(np.nanmean(b, 1)), "tail4_ap_ci95": ci(b[:, tail_idx].mean(1)),
                            "per_class_ap_ci95": {LABELS[c]: ci(b[:, c]) for c in range(len(LABELS))}}
        (RESULTS / f"{run}.json").write_text(json.dumps(res, indent=2))
        rows.append({"run": run, "macro_ap": res["macro_ap"], "macro_ap_lo": res["bootstrap"]["macro_ap_ci95"][0],
                     "macro_ap_hi": res["bootstrap"]["macro_ap_ci95"][1], "tail4_ap": res["tail4_ap"],
                     "tail4_ap_lo": res["bootstrap"]["tail4_ap_ci95"][0], "tail4_ap_hi": res["bootstrap"]["tail4_ap_ci95"][1],
                     "macro_auroc": res["macro_auroc"], "macro_f1": res["macro_f1_val_tuned"], "macro_ece": res["macro_ece"],
                     **{f"ap_{c}": res["per_class_ap"][c] for c in tail_classes()},
                     **{f"sens95_{c}": res["sens_at_95spec"][c]["test_sens"] for c in tail_classes()}})
        print(run, {k2: round(v, 4) for k2, v in rows[-1].items() if k2 != "run"}, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")

    names = list(preds)
    for pair in args.compare:
        if pair.count(":") != 1:
            raise ValueError(f"--compare expects a:b pairs, got {pair!r}")
        a, b = pair.split(":")
        ia, ib = names.index(a), names.index(b)
        d = boot[:, ia] - boot[:, ib]
        pa, pb = per_class_ap(preds[a]["test_y"], preds[a]["test_p"]), per_class_ap(preds[b]["test_y"], preds[b]["test_p"])
        cmp = {"a": a, "b": b, "n_boot": args.n_boot, "unit": "patient (paired resample)",
               "macro_ap_diff": float(np.nanmean(pa) - np.nanmean(pb)), "macro_ap_diff_ci95": ci(np.nanmean(d, 1)),
               "tail4_ap_diff": float(pa[tail_idx].mean() - pb[tail_idx].mean()), "tail4_ap_diff_ci95": ci(d[:, tail_idx].mean(1)),
               "per_class_ap_diff": {LABELS[c]: float(pa[c] - pb[c]) for c in range(len(LABELS))},
               "per_class_ap_diff_ci95": {LABELS[c]: ci(d[:, c]) for c in range(len(LABELS))}}
        for key in ("macro_ap", "tail4_ap"):
            lo, hi = cmp[f"{key}_diff_ci95"]
            cmp[f"{key}_significant"] = bool(lo > 0 or hi < 0)
        (RESULTS / f"compare_{a}_vs_{b}.json").write_text(json.dumps(cmp, indent=2))
        print("COMPARE", a, "-", b, json.dumps({k: cmp[k] for k in ("macro_ap_diff", "macro_ap_diff_ci95",
                                                                    "tail4_ap_diff", "tail4_ap_diff_ci95")}), flush=True)


if __name__ == "__main__":
    main()
