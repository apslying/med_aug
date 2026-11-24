"""Live demo (< 2 min on one T4): generate 4 synthetic tail-class CXRs from a prompt with the LoRA generator,
then classify 4 real test images with the trained classifier and show the tail-class probabilities.

Usage: PYTHONPATH=src python demo/demo.py --prompt "PA chest x-ray with hernia" [--run run4_ours]
Writes demo/demo_output.png and prints a table.
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from medaug.data import to_input
from medaug.generate import load_pipe, run
from medaug.models import build_classifier
from medaug.paths import IMG_SIZE, LABELS, N_IMAGES, PROC, RUNS, pretty, tail_classes

LORA = RUNS / "lora_sd15" / "step2000"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="PA chest x-ray with hernia")
    ap.add_argument("--run", default="run4_ours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=5.0)
    args = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()

    print(f"[1/2] generating 4 images: '{args.prompt}'", flush=True)
    pipe = load_pipe(LORA, dev)
    syn = run(pipe, [args.prompt] * 4, range(args.seed, args.seed + 4), args.guidance, dev)
    del pipe
    torch.cuda.empty_cache()

    print(f"[2/2] classifying 4 real test images with {args.run}", flush=True)
    meta = pd.read_parquet(PROC / "meta.parquet")
    real = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode="r", shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    rng = np.random.default_rng(args.seed)
    tail = tail_classes()
    rows = [int(rng.choice(np.flatnonzero((meta["split"].values == "test") & (meta[c].values == 1)))) for c in tail]
    ck = torch.load(RUNS / args.run / "best.pt", map_location=dev)
    model = build_classifier(pretrained=False).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = __import__("json").loads((PROC / "norm.json").read_text())
    x = torch.from_numpy(np.stack([real[r] for r in rows])).unsqueeze(1).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        prob = torch.sigmoid(model(to_input(x, norm["mean"], norm["std"])).float()).cpu().numpy()

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6))
    for j in range(4):
        axes[0, j].imshow(syn[j], cmap="gray"); axes[0, j].set_title(f"synthetic #{j + 1}", fontsize=9)
        axes[1, j].imshow(real[rows[j]], cmap="gray")
        truth = [pretty(l) for l in LABELS if meta.loc[rows[j], l] == 1]
        txt = "\n".join(f"{pretty(c)}: {prob[j, LABELS.index(c)]:.2f}" for c in tail)
        axes[1, j].set_title(f"real test: {', '.join(truth)}", fontsize=8)
        axes[1, j].set_xlabel(txt, fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Top: '{args.prompt}' (SD v1.5 + NIH LoRA).  Bottom: {args.run} tail-class probabilities", fontsize=10)
    out = Path(__file__).resolve().parent / "demo_output.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(pd.DataFrame(prob[:, [LABELS.index(c) for c in tail]], columns=tail,
                       index=[meta.loc[r, "file"] for r in rows]).round(3).to_string())
    print(f"saved {out}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
