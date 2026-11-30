"""Training-curve figures: LoRA loss, classifier training loss, classifier val AP per epoch.

Step 1 (--extract, needs scratch): parse SLURM logs + runs/*/history.json into results/training_curves.json.
Step 2 (default): plot from results/training_curves.json -> figures/{lora_loss,clf_train_loss,clf_val_ap}.{pdf,png}

Usage: PYTHONPATH=src python figures/make_training_curves.py [--extract]

Logged losses are single-batch values (LoRA: every 50 steps, bs 4; classifier: every 200 steps, bs 64), so the
plots show the raw points faintly plus a moving average.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from make_figures import INK2, MUTED, RUN_COLOR, RUNS, save  # noqa: E402  (also applies the shared rcParams)

from medaug.paths import RESULTS, RUNS as RUN_DIR, tail_classes  # noqa: E402

LOGS = Path("/scratch/user/hw987/logs")
CURVES = RESULTS / "training_curves.json"
LORA_JOBS = ["medaug_lora_20673753.out", "medaug_lora_20673821.out"]  # steps 1-1000, resumed 1001-2000
SEED_RUNS = [("run3_imb", "3 weighted BCE + aug"), ("run4_ours", "4 + synthetic"),
             ("run4b_calib", "4b + synthetic, calibrated dedup")]
WEIGHTED = {"run3_imb", "run4_ours", "run4b_calib"}  # pos-weighted BCE: loss scale differs from plain BCE


def single_log(name):
    hits = sorted(glob.glob(str(LOGS / f"medaug_{name}_[0-9]*.out")))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one log for {name}, found {hits}")
    return Path(hits[0])


def extract():
    lora = []
    for job in LORA_JOBS:
        for line in (LOGS / job).read_text().splitlines():
            if line.startswith('{"step"'):
                lora.append(json.loads(line))
    lora = sorted({r["step"]: r for r in lora}.values(), key=lambda r: r["step"])

    clf = {}
    names = [r for r, _ in RUNS] + [f"{r}_s{s}" for r, _ in SEED_RUNS for s in (1, 2, 3)]
    pat = re.compile(r"^ep (\d+) step (\d+) loss ([\d.]+)")
    for name in names:
        loss = [{"epoch": int(m[1]), "step": int(m[2]), "loss": float(m[3])}
                for m in map(pat.match, single_log(name).read_text().splitlines()) if m]
        hist = json.loads((RUN_DIR / name / "history.json").read_text())
        val = [{"epoch": h["epoch"], "val_macro_ap": h["val_macro_ap"], "val_ap": h["val_ap"]} for h in hist]
        clf[name] = {"train_loss": loss, "val": val}
    CURVES.write_text(json.dumps({"lora": lora, "classifier": clf}, indent=1))
    print(f"wrote {CURVES}: {len(lora)} LoRA points, {len(clf)} classifier runs")


def moving_avg(y, k):
    y = np.asarray(y, float)
    k = min(k, len(y))
    pad = np.concatenate([np.full(k // 2, y[0]), y, np.full(k - 1 - k // 2, y[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def fig_lora(lora):
    """The resumed job (steps 1001-2000) re-seeded its generator with the same seed, so step s+1000 saw exactly
    the batch, timesteps and noise of step s. Single-batch loss is dominated by the sampled timesteps, so the raw
    curve is not a convergence curve; the paired comparison (same inputs, 1000 steps apart) is."""
    loss = {r["step"]: r["loss"] for r in lora}
    step = np.array(sorted(loss))
    c1, c2 = RUN_COLOR["run1_raw"], RUN_COLOR["run2_aug"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    first = step <= 1000
    ax.plot(step[first], [loss[s] for s in step[first]], "-o", lw=1, ms=4, color=c1, label="job 1")
    ax.plot(step[~first], [loss[s] for s in step[~first]], "-o", lw=1, ms=4, color=c2,
            label="resumed job")
    ax.axvline(1000, color=MUTED, lw=1, ls="--")
    ax.set(xlabel="step (batch 4)", ylabel="noise-prediction MSE (single batch)", title="Logged LoRA loss")
    ax.set_ylim(0, max(loss.values()) * 1.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)

    ax = axes[1]
    pairs = np.array([(loss[s], loss[s + 1000]) for s in step if s + 1000 in loss])
    rel = 1 - pairs[:, 1] / pairs[:, 0]
    lim = [0, pairs.max() * 1.08]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.plot(pairs[:, 0], pairs[:, 1], "o", ms=5, color=c2, mec="white", mew=0.8)
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="loss at step s", ylabel="loss at step s + 1000",
           title="Same batch, timesteps, noise")
    ax.text(0.04, 0.96, f"{(rel > 0).sum()}/{len(rel)} pairs lower\nmean −{rel.mean():.1%}", transform=ax.transAxes,
            va="top", fontsize=7.5, color=INK2)
    fig.suptitle("LoRA fine-tuning of SD v1.5 on NIH train (rank 16, lr 1e-4)", fontsize=9, y=1.02)
    save(fig, "lora_loss")


def fig_train_loss(clf):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    for ax, weighted in zip(axes, (False, True)):
        for run, label in RUNS:
            if (run in WEIGHTED) != weighted:
                continue
            pts = clf[run]["train_loss"]
            step = np.array([p["step"] for p in pts])
            loss = np.array([p["loss"] for p in pts])
            c = RUN_COLOR[run]
            ax.plot(step, loss, lw=0.8, color=c, alpha=0.25)
            ax.plot(step, moving_avg(loss, 9), lw=2, color=c, label=label)
        ax.set(xlabel="step (batch 64)", title="pos-weighted BCE" if weighted else "plain BCE")
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("training loss")
    fig.suptitle("Classifier training loss (seed 0; faint = logged every 200 steps, solid = moving avg)",
                 fontsize=9, y=1.03)
    save(fig, "clf_train_loss")


def fig_val_ap(clf):
    tail = tail_classes()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for run, label in RUNS:
        v = clf[run]["val"]
        ep = [h["epoch"] + 1 for h in v]
        ap = [h["val_macro_ap"] for h in v]
        ax.plot(ep, ap, "-o", lw=2, ms=4, color=RUN_COLOR[run], label=label)
        best = int(np.argmax(ap))
        ax.plot(ep[best], ap[best], "o", ms=9, mfc="none", mec=RUN_COLOR[run], mew=1.2)
    ax.set(xlabel="epoch", ylabel="val macro AP (14 classes)", title="All runs, seed 0\n(ring = best epoch, checkpoint used)")
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1]
    for run, label in SEED_RUNS:
        curves = []
        for name in [run] + [f"{run}_s{s}" for s in (1, 2, 3)]:
            curves.append([np.mean([h["val_ap"][c] for c in tail]) for h in clf[name]["val"]])
        n = max(map(len, curves))  # early stopping -> unequal lengths; aggregate over seeds still running
        ep = np.arange(1, n + 1)
        mean = np.array([np.mean([c[i] for c in curves if len(c) > i]) for i in range(n)])
        lo = np.array([np.min([c[i] for c in curves if len(c) > i]) for i in range(n)])
        hi = np.array([np.max([c[i] for c in curves if len(c) > i]) for i in range(n)])
        c = RUN_COLOR[run]
        ax.fill_between(ep, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(ep, mean, "-o", lw=2, ms=4, color=c, label=label)
    ax.set(xlabel="epoch", ylabel="val tail-4 AP", title="Tail classes, 4 seeds\n(line = mean, band = min-max)")
    ax.legend(fontsize=6.5, loc="lower right")
    save(fig, "clf_val_ap")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="re-parse logs/histories on scratch first")
    args = ap.parse_args()
    if args.extract or not CURVES.exists():
        extract()
    data = json.loads(CURVES.read_text())
    fig_lora(data["lora"])
    fig_train_loss(data["classifier"])
    fig_val_ap(data["classifier"])


if __name__ == "__main__":
    main()
