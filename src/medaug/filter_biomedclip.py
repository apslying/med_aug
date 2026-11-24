"""BiomedCLIP fidelity + diversity filter for synthetic images.

Fidelity score = cos(img, "chest x-ray showing <class>") - cos(img, "normal chest x-ray, no finding").
tau per class = 15th percentile of the score on REAL VAL positives (>= 85% of them pass).
Diversity: within each class, greedy in descending score order, drop an image whose cosine similarity
to an already-kept image exceeds 0.95.

Usage: python -m medaug.filter_biomedclip [--tag raw]
  -> synth/filtered.npz, synth/unfiltered.npz, results/filter_stats.json, results/filter_scores.json
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from medaug.paths import IMG_SIZE, LABELS, N_IMAGES, PROC, RESULTS, SYNTH, pretty, tail_classes

MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
NEG_PROMPT = "normal chest x-ray, no finding"
PASS_FRAC = 0.85
DEDUP_SIM = 0.95


def load_model(dev):
    import open_clip
    model, preprocess = open_clip.create_model_from_pretrained(MODEL)
    tok = open_clip.get_tokenizer(MODEL)
    return model.to(dev).eval(), preprocess, tok


@torch.no_grad()
def embed_images(model, preprocess, imgs_u8, dev, bs=256):
    from PIL import Image
    out = []
    for i in range(0, len(imgs_u8), bs):
        x = torch.stack([preprocess(Image.fromarray(im).convert("RGB")) for im in imgs_u8[i:i + bs]]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            f = model.encode_image(x)
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_texts(model, tok, texts, dev):
    f = model.encode_text(tok(texts, context_length=256).to(dev))
    return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()


def greedy_dedup(emb, order, thr):
    kept = []
    for i in order:
        if kept and (emb[kept] @ emb[i]).max() > thr:
            continue
        kept.append(i)
    return np.array(kept, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="raw")
    ap.add_argument("--dedup", type=float, default=DEDUP_SIM, help="drop if cos to a kept image exceeds this")
    ap.add_argument("--out", default="filtered", help="output name: synth/<out>.npz, results/filter_stats<suffix>.json")
    args = ap.parse_args()
    suffix = "" if args.out == "filtered" else "_" + args.out.removeprefix("filtered_")
    dev = torch.device("cuda")
    tail = tail_classes()
    model, preprocess, tok = load_model(dev)
    pos_txt = embed_texts(model, tok, [f"chest x-ray showing {pretty(c)}" for c in tail], dev)
    neg_txt = embed_texts(model, tok, [NEG_PROMPT], dev)[0]

    # thresholds from real val positives
    meta = pd.read_parquet(PROC / "meta.parquet")
    real = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode="r", shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    tau, val_scores = {}, {}
    for k, c in enumerate(tail):
        rows = np.flatnonzero((meta["split"].values == "val") & (meta[c].values == 1))
        e = embed_images(model, preprocess, real[rows], dev)
        s = e @ pos_txt[k] - e @ neg_txt
        tau[c] = float(np.quantile(s, 1 - PASS_FRAC))
        val_scores[c] = s.tolist()
        print(f"{c}: {len(rows)} real val positives, tau={tau[c]:.4f}", flush=True)

    shards = sorted(SYNTH.glob(f"{args.tag}_*.npz"))
    assert shards, f"no {args.tag}_*.npz shards in {SYNTH}"
    # allow_pickle: shards written by our generate.py under pandas 3 stored prompts as an object array
    parts = [np.load(p, allow_pickle=True) for p in shards]
    imgs = np.concatenate([z["images"] for z in parts])
    labels = np.concatenate([z["labels"] for z in parts])
    target = np.concatenate([z["target_class"] for z in parts])
    prompt = np.concatenate([np.asarray(z["prompt"], dtype=str) for z in parts])
    print(f"{len(imgs)} synthetic images from {len(shards)} shards", flush=True)
    emb = embed_images(model, preprocess, imgs, dev)

    score = np.full(len(imgs), np.nan, dtype=np.float32)
    keep_all, stats, syn_scores = [], {"tau": tau, "pass_frac_real_val": PASS_FRAC, "dedup_cos": args.dedup,
                                        "neg_prompt": NEG_PROMPT, "per_class": {}}, {}
    for k, c in enumerate(tail):
        idx = np.flatnonzero(target == LABELS.index(c))
        s = emb[idx] @ pos_txt[k] - emb[idx] @ neg_txt
        score[idx] = s
        passed = idx[s > tau[c]]
        order = passed[np.argsort(-score[passed])]
        kept = greedy_dedup(emb, order, args.dedup)
        keep_all.append(kept)
        stats["per_class"][c] = {"generated": int(len(idx)), "pass_fidelity": int(len(passed)),
                                 "kept_after_dedup": int(len(kept)),
                                 "real_val_pass_rate": float(np.mean(np.array(val_scores[c]) > tau[c]))}
        syn_scores[c] = s.tolist()
        print(c, stats["per_class"][c], flush=True)
    keep = np.sort(np.concatenate(keep_all))

    if args.out == "filtered":
        np.savez(SYNTH / "unfiltered.npz", images=imgs, labels=labels, target_class=target, prompt=prompt, score=score)
    np.savez(SYNTH / f"{args.out}.npz", images=imgs[keep], labels=labels[keep], target_class=target[keep],
             prompt=prompt[keep], score=score[keep], src_idx=keep)
    stats["n_kept_total"] = int(len(keep))
    (RESULTS / f"filter_stats{suffix}.json").write_text(json.dumps(stats, indent=2))
    if args.out == "filtered":
        (RESULTS / "filter_scores.json").write_text(json.dumps({"tau": tau, "real_val": val_scores, "synthetic": syn_scores}))
    print(f"kept {len(keep)}/{len(imgs)} -> {SYNTH / (args.out + '.npz')}", flush=True)


if __name__ == "__main__":
    main()
