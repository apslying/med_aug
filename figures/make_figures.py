"""Build all report/slide/website figures from results/*.json (+ image data on scratch for sample grids).

Usage: PYTHONPATH=src python figures/make_figures.py [--images]
Each figure is skipped (with a message) if its inputs don't exist yet. Writes figures/<name>.pdf and .png.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from medaug.paths import FIGURES, IMG_SIZE, LABELS, N_IMAGES, PROC, RESULTS, SYNTH, pretty, tail_classes

# reference categorical palette, fixed order (dataviz skill references/palette.md, light mode)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
RUNS = [("run1_raw", "1 BCE, no aug"), ("run2_aug", "2 BCE + aug"), ("run3_imb", "3 weighted BCE + aug"),
        ("run4_ours", "4 weighted BCE + aug + synthetic"), ("run5_bce_syn", "5 BCE + aug + synthetic"),
        ("run4b_calib", "4b as 4, calibrated dedup (post-hoc)")]
RUN_COLOR = {r: SERIES[i] for i, (r, _) in enumerate(RUNS)}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def available_runs():
    return [(r, lab) for r, lab in RUNS if (RESULTS / f"{r}.json").exists()]


def fig_class_freq():
    st = load("split_stats.json")
    if not st:
        return print("skip class_freq (no split_stats.json)")
    tail = set(st["tail_classes"])
    counts = st["positives"]["train"]
    labs = sorted(LABELS, key=lambda lab: counts[lab])
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    colors = [SERIES[1] if lab in tail else "#b5b4ae" for lab in labs]
    ax.barh(range(len(labs)), [counts[lab] for lab in labs], color=colors, height=0.7, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(labs)), [pretty(lab) for lab in labs])
    for i, lab in enumerate(labs):
        ax.text(counts[lab] * 1.08, i, f"{counts[lab]:,}", va="center", fontsize=7, color=INK2)
    ax.set_xlabel("positive training images (log scale)")
    ax.set_xlim(right=max(counts.values()) * 3)
    ax.grid(axis="y", visible=False)
    ax.set_title("NIH ChestX-ray14 train split: tail-4 classes in orange", fontsize=9, color=INK, loc="left")
    save(fig, "class_freq")


def grouped_bars(ax, groups, runs, value_fn, err_fn=None):
    n = len(runs)
    w = 0.8 / n
    for k, (run, label) in enumerate(runs):
        x = np.arange(len(groups)) + (k - (n - 1) / 2) * w
        vals = [value_fn(run, g) for g in groups]
        kw = {}
        if err_fn:
            lohi = np.array([err_fn(run, g) for g in groups])
            kw = dict(yerr=[np.array(vals) - lohi[:, 0], lohi[:, 1] - np.array(vals)], ecolor=INK2, capsize=0,
                      error_kw={"linewidth": 0.8})
        ax.bar(x, vals, w * 0.9, color=RUN_COLOR[run], label=label, **kw)
    ax.set_xticks(range(len(groups)), [pretty(g) if g in LABELS else g for g in groups])
    ax.grid(axis="x", visible=False)


def fig_ap():
    runs = available_runs()
    if not runs:
        return print("skip tail_ap (no run results)")
    res = {r: load(f"{r}.json") for r, _ in runs}
    groups = tail_classes() + ["Tail-4 mean", "Macro (14)"]

    def val(run, g):
        if g == "Tail-4 mean":
            return res[run]["tail4_ap"]
        if g == "Macro (14)":
            return res[run]["macro_ap"]
        return res[run]["per_class_ap"][g]

    def err(run, g):
        b = res[run]["bootstrap"]
        if g == "Tail-4 mean":
            return b["tail4_ap_ci95"]
        if g == "Macro (14)":
            return b["macro_ap_ci95"]
        return b["per_class_ap_ci95"][g]

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    grouped_bars(ax, groups, runs, val, err)
    ax.set_ylabel("test PR-AUC (AP)")
    ax.legend(ncol=min(len(runs), 3), fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.22))
    save(fig, "tail_ap")


def fig_sens95():
    runs = available_runs()
    if not runs:
        return print("skip sens95")
    res = {r: load(f"{r}.json") for r, _ in runs}
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    grouped_bars(ax, tail_classes(), runs, lambda r, g: res[r]["sens_at_95spec"][g]["test_sens"])
    ax.set_ylabel("test sensitivity\n(val-locked 95% spec.)")
    ax.legend(ncol=min(len(runs), 3), fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.25))
    save(fig, "sens95")


def fig_calibration():
    pair = [r for r in ("run3_imb", "run4_ours") if (RESULTS / f"{r}.json").exists()]
    if not pair:
        return print("skip calibration")
    res = {r: load(f"{r}.json") for r in pair}
    tail = tail_classes()
    fig, axes = plt.subplots(1, len(tail), figsize=(7.0, 2.0), sharey=True)
    names = dict(RUNS)
    for ax, c in zip(axes, tail):
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle="--")
        for r in pair:
            rc = res[r]["reliability_tail"][c]
            pts = [(x, y) for x, y, n in zip(rc["conf"], rc["acc"], rc["count"]) if x is not None and n >= 10]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=RUN_COLOR[r], linewidth=2, marker="o", markersize=3, label=names[r])
        ax.set_title(f"{pretty(c)} (ECE " + ", ".join(f"{res[r]['ece'][c]:.3f}" for r in pair) + ")", fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("predicted prob.")
    axes[0].set_ylabel("observed freq.")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "calibration")


def fig_filter_hist():
    sc = load("filter_scores.json")
    if not sc:
        return print("skip filter_hist")
    tail = tail_classes()
    fig, axes = plt.subplots(1, len(tail), figsize=(7.0, 1.9), sharey=False)
    for ax, c in zip(axes, tail):
        real, syn = np.array(sc["real_val"][c]), np.array(sc["synthetic"][c])
        bins = np.linspace(min(real.min(), syn.min()), max(real.max(), syn.max()), 30)
        ax.hist(real, bins, density=True, color=SERIES[0], alpha=0.6, label="real val positives")
        ax.hist(syn, bins, density=True, color=SERIES[1], alpha=0.6, label="synthetic")
        ax.axvline(sc["tau"][c], color=INK, linewidth=1)
        ax.set_title(pretty(c), fontsize=8)
        ax.set_yticks([])
        ax.grid(False)
    axes[0].legend(fontsize=6, loc="upper left")
    fig.supxlabel("BiomedCLIP score: sim(class) − sim(normal); line = τ", fontsize=8, y=-0.12)
    save(fig, "filter_hist")


def fig_sample_grid(n=4, seed=0):
    import pandas as pd
    fpath = SYNTH / "filtered_calib.npz"
    if not fpath.exists():
        fpath = SYNTH / "filtered.npz"
    if not (fpath.exists() and (PROC / "meta.parquet").exists()):
        return print("skip sample_grid")
    meta = pd.read_parquet(PROC / "meta.parquet")
    real = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode="r", shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    z = np.load(fpath, allow_pickle=True)
    zu = np.load(SYNTH / "unfiltered.npz", allow_pickle=True)
    rng = np.random.default_rng(seed)
    tail = tail_classes()
    fig, axes = plt.subplots(len(tail), 2 * n, figsize=(2 * n * 0.95, len(tail) * 1.0))
    for i, c in enumerate(tail):
        rrows = rng.choice(np.flatnonzero((meta["split"].values == "train") & (meta[c].values == 1)), n, replace=False)
        cand = np.flatnonzero(z["target_class"] == LABELS.index(c))
        src, label = (z, pretty(c)) if len(cand) >= n else (zu, f"{pretty(c)}*")
        if len(cand) < n:  # no image of this class passed the filter: show unfiltered ones, marked with *
            cand = np.flatnonzero(zu["target_class"] == LABELS.index(c))
        sidx = rng.choice(cand, n, replace=False)
        ims = [real[r] for r in rrows] + [src["images"][s] for s in sidx]
        for j, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[i, 0].set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center")
    axes[0, 0].set_title("real (train)", fontsize=8, loc="left")
    axes[0, n].set_title("synthetic (filtered)", fontsize=8, loc="left")
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "sample_grid")


def fig_base_vs_lora_grid(n=2, shard=0):
    """Same prompt and seed, LoRA-adapted vs base SD v1.5 (ablation 3); first n images per tail class in a shard."""
    fl, fb = SYNTH / f"raw_{shard:02d}.npz", SYNTH / f"base_{shard:02d}.npz"
    if not (fl.exists() and fb.exists()):
        return print("skip base_vs_lora_grid")
    zl, zb = np.load(fl, allow_pickle=True), np.load(fb, allow_pickle=True)
    assert (zl["seed"] == zb["seed"]).all() and (zl["prompt"] == zb["prompt"]).all(), "shards not paired"
    tail = tail_classes()
    fig, axes = plt.subplots(len(tail), 2 * n, figsize=(2 * n * 0.95, len(tail) * 1.0))
    for i, c in enumerate(tail):
        idx = np.flatnonzero(zl["target_class"] == LABELS.index(c))[:n]
        for k, j in enumerate(idx):
            for col, z in ((2 * k, zl), (2 * k + 1, zb)):
                ax = axes[i, col]
                ax.imshow(z["images"][j], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if i == 0:
                    ax.set_title("LoRA" if z is zl else "base SD", fontsize=8)
        axes[i, 0].set_ylabel(pretty(c), fontsize=8, rotation=0, ha="right", va="center")
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "base_vs_lora_grid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true", help="also build image grids (needs scratch data)")
    args = ap.parse_args()
    fig_class_freq()
    fig_ap()
    fig_sens95()
    fig_calibration()
    fig_filter_hist()
    if args.images:
        fig_sample_grid()
        fig_base_vs_lora_grid()


if __name__ == "__main__":
    main()
