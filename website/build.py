"""Build website/data.js (all numbers shown on the interactive project page) from results/*.json.

Usage: PYTHONPATH=src python website/build.py
index.html / app.js / style.css are hand-written and read window.DATA; no number on the page is typed by hand.
Image sprites come from website/make_tiles.py (scripts/14_web_tiles.sbatch) and are folded in from assets/tiles.json.
The previous blog-post site is kept in website_v1/.
"""
import json
import shutil
from pathlib import Path

import yaml

from medaug.paths import LABELS, RESULTS, pretty, tail_classes

WEB = Path(__file__).resolve().parent
REPO = WEB.parent
RUNS = {
    "run1_raw": ("1", "BCE"),
    "run2_aug": ("2", "BCE + aug."),
    "run3_imb": ("3", "weighted BCE + aug."),
    "run4_ours": ("4", "weighted BCE + aug. + filtered synthetic"),
    "run5_bce_syn": ("5", "BCE + aug. + filtered synthetic"),
    "run4b_calib": ("4b", "as 4, dedup threshold calibrated on real images"),
    "run6_unfilt": ("6", "as 4b, unfiltered synthetic (same counts)"),
    "run7_syn25": ("7a", "as 4b, 25% of the filtered pool"),
    "run7_syn50": ("7b", "as 4b, 50% of the filtered pool"),
    "run8_base": ("8", "as 4b, base SD v1.5 generator (no LoRA)"),
}
COPY = {"report/main.pdf": "report.pdf", "slides/slides.pdf": "slides.pdf", "slides/slides.pptx": "slides.pptx"}


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def rnd(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: rnd(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [rnd(v, nd) for v in x]
    return x


def synthetic_count(run):
    """Synthetic images a config trains on: kept counts of its filtered file, capped per class by the config."""
    cfg = yaml.safe_load((REPO / "configs" / f"{run}.yaml").read_text())
    syn = cfg.get("synthetic")
    if not syn:
        return 0
    cap = cfg.get("synthetic_max_per_class")
    if syn == "unfiltered.npz":
        return sum(cap.values())
    stem = syn.removesuffix(".npz")
    stats = load("filter_stats.json" if stem == "filtered" else f"filter_stats_{stem.removeprefix('filtered_')}.json")
    kept = {c: v["kept_after_dedup"] for c, v in stats["per_class"].items()}
    return sum(min(n, cap[c]) for c, n in kept.items() if c in cap) if cap else sum(kept.values())


def run_entry(run):
    r = load(f"{run}.json")
    if not r:
        return None
    b = r["bootstrap"]
    tail = tail_classes()
    short, label = RUNS[run]
    return rnd({
        "id": run, "short": short, "label": label, "n_synthetic": synthetic_count(run),
        "macro_ap": r["macro_ap"], "macro_ap_ci": b["macro_ap_ci95"],
        "tail4_ap": r["tail4_ap"], "tail4_ap_ci": b["tail4_ap_ci95"],
        "macro_auroc": r["macro_auroc"], "macro_ece": r["macro_ece"],
        "tail_sens95": sum(r["sens_at_95spec"][c]["test_sens"] for c in tail) / len(tail),
        "per_class_ap": r["per_class_ap"], "per_class_ap_ci": b["per_class_ap_ci95"],
        "per_class_auroc": r["per_class_auroc"],
        "sens95": {c: r["sens_at_95spec"][c]["test_sens"] for c in tail},
        "reliability": r["reliability_tail"],
    })


def compares():
    out = {}
    for p in sorted(RESULTS.glob("compare_*.json")):
        c = json.loads(p.read_text())
        out[f"{c['a']}:{c['b']}"] = rnd({k: c[k] for k in ("tail4_ap_diff", "tail4_ap_diff_ci95", "macro_ap_diff",
                                                            "macro_ap_diff_ci95", "tail4_ap_significant")})
    return out


def seeds():
    d = load("seed_summary.json")
    tail = tail_classes()
    per_run = {k: {"tail4_ap": v["tail4_ap"], "macro_ap": v["macro_ap"],
                   "tail_ap": {c: v["per_class_ap"][c] for c in tail}} for k, v in d["per_run"].items()}
    effects = {k: {m: {kk: v[m][kk] for kk in ("per_seed", "mean", "sd", "t_ci95") if kk in v[m]}
                   for m in ("tail4_ap", "macro_ap")} for k, v in d["effects"].items()}
    return rnd({"seeds": d["seeds"], "per_run": per_run, "effects": effects, "config_stats": d["config_stats"],
                "spread": d["baseline_seed_spread"]})


def filt():
    s, fs = load("filter_scores.json"), load("filter_stats.json")
    stats = {name: {"dedup_cos": f["dedup_cos"], "n_kept_total": f["n_kept_total"], "per_class": f["per_class"]}
             for name, f in (("orig", fs), ("calib", load("filter_stats_calib.json")),
                             ("base_calib", load("filter_stats_base_calib.json"))) if f}
    diag = load("filter_diag.json")
    # 6 decimals: the page recomputes tau (np.quantile, linear) and counts (score > tau) from these scores, and
    # must reproduce pass_fidelity in filter_stats.json exactly
    return rnd({"tau": s["tau"], "real": s["real_val"], "synthetic": s["synthetic"],
                "pass_frac_real_val": fs["pass_frac_real_val"], "neg_prompt": fs["neg_prompt"], "stats": stats,
                "diag": {k: diag[k] for k in ("real_real_other_patient", "syn_syn_all", "syn_to_real_train")}}, 6)


def curves():
    t = load("training_curves.json")
    return rnd({"lora": [[p["step"], p["loss"]] for p in t["lora"]],
                "val_ap": {r: [[v["epoch"], v["val_macro_ap"]] for v in t["classifier"][r]["val"]]
                           for r in ("run1_raw", "run2_aug", "run3_imb", "run4_ours", "run5_bce_syn")
                           if r in t["classifier"]}})


def main():
    for src, dst in COPY.items():
        if (REPO / src).exists():
            shutil.copy(REPO / src, WEB / dst)
    tiles_path = WEB / "assets" / "tiles.json"
    st = load("split_stats.json")
    data = {
        "labels": LABELS, "tail": tail_classes(), "pretty": {c: pretty(c) for c in LABELS},
        "split": {k: st[k] for k in ("n_images", "n_patients", "positives", "lora_subset")},
        "runs": [e for e in (run_entry(r) for r in RUNS) if e],
        "compare": compares(), "seeds": seeds(), "filter": filt(), "curves": curves(),
        "guidance": load("guidance.json")["guidance"],
        "tiles": json.loads(tiles_path.read_text()) if tiles_path.exists() else None,
    }
    js = "// Generated by website/build.py from results/*.json. Do not edit.\nwindow.DATA = " + \
         json.dumps(data, separators=(",", ":")) + ";\n"
    (WEB / "data.js").write_text(js)
    if data["tiles"] is None:
        print("warning: assets/tiles.json missing; run scripts/14_web_tiles.sbatch, then rebuild")
    print(f"wrote {WEB / 'data.js'} ({len(js) / 1e3:.0f} kB, {len(data['runs'])} runs)")


if __name__ == "__main__":
    main()
