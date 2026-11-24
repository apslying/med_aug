"""Diagnose the BiomedCLIP dedup step: is cos > 0.95 'near-duplicate' for chest X-rays at all?

Compares nearest-neighbour cosine similarity among (a) real TRAIN images of different patients, (b) synthetic images,
(c) synthetic -> nearest real train image (memorization check). Train split only; no val/test images are used.

Usage: python -m medaug.filter_diag --n-real 3000
  -> results/filter_diag.json, synth/emb_diag.npz
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from medaug.filter_biomedclip import embed_images, load_model
from medaug.paths import IMG_SIZE, LABELS, N_IMAGES, PROC, RESULTS, SYNTH, tail_classes

Q = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


def nn_sim(a, b=None, groups=None):
    """Max cosine similarity of each row of a to rows of b (or to other rows of a; excluding same-group rows)."""
    ta = torch.from_numpy(a).cuda()
    tb = ta if b is None else torch.from_numpy(b).cuda()
    s = ta @ tb.T
    if b is None:
        s.fill_diagonal_(-1)
        if groups is not None:
            g = torch.from_numpy(groups).cuda()
            s[g[:, None] == g[None, :]] = -1
    return s.max(1).values.cpu().numpy()


def quant(x):
    return {f"q{int(q * 100)}": float(np.quantile(x, q)) for q in Q} | {"frac_gt_0.95": float((x > 0.95).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=3000)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, preprocess, _ = load_model(dev)
    meta = pd.read_parquet(PROC / "meta.parquet")
    real = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode="r", shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    rng = np.random.default_rng(0)
    train = np.flatnonzero(meta["split"].values == "train")
    rows = np.sort(rng.choice(train, args.n_real, replace=False))
    e_real = embed_images(model, preprocess, real[rows], dev)
    pats = meta["patient"].values[rows]

    z = np.load(SYNTH / "unfiltered.npz", allow_pickle=True)
    e_syn = embed_images(model, preprocess, z["images"], dev)
    target = z["target_class"]

    out = {"n_real_train": int(len(rows)), "n_synthetic": int(len(e_syn)),
           "real_real_other_patient": quant(nn_sim(e_real, groups=pats)),
           "syn_syn_all": quant(nn_sim(e_syn)),
           "syn_to_real_train": quant(nn_sim(e_syn, e_real)),
           "per_class_syn_syn": {}}
    for c in tail_classes():
        idx = np.flatnonzero(target == LABELS.index(c))
        out["per_class_syn_syn"][c] = quant(nn_sim(e_syn[idx]))
        # same-size real comparison: real train positives of c (different patients)
        pos = np.flatnonzero(meta[c].values[rows] == 1)
        if len(pos) > 5:
            out["per_class_syn_syn"][c]["real_pos_same_class_other_patient"] = quant(nn_sim(e_real[pos], groups=pats[pos]))
    np.savez(SYNTH / "emb_diag.npz", e_real=e_real, real_rows=rows, e_syn=e_syn)
    (RESULTS / "filter_diag.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
