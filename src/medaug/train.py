"""Train one DenseNet-121 run fully specified by a YAML config.

Usage: python -m medaug.train --config configs/run2_aug.yaml [--max-steps 200]
Outputs in runs/<name>/: best.pt, preds.npz (val/test probabilities at the best epoch), history.json.
With --max-steps it only measures throughput/memory and writes sizing.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from medaug.data import ImageStore, batch_iter, to_input
from medaug.losses import damped_pos_weight, multilabel_bce
from medaug.metrics import per_class_ap
from medaug.models import build_classifier
from medaug.paths import LABELS, RUNS


def predict(model, store, rows, batch_size, dev, mean, std):
    model.eval()
    out = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    pos = {r: i for i, r in enumerate(rows)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _, _, idx in batch_iter(store, rows, batch_size * 2, shuffle=False):
            logits = model(to_input(x.to(dev, non_blocking=True), mean, std, aug=False))
            out[[pos[r] for r in idx]] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="sizing mode: run N steps, report speed/memory, exit")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    name = cfg["name"]
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 0))
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    t_load = time.time()
    store = ImageStore(synth_file=cfg.get("synthetic"), synth_max_per_class=cfg.get("synthetic_max_per_class"),
                       seed=cfg.get("seed", 0))
    print(f"loaded images in {time.time() - t_load:.0f}s; synthetic={store.n_syn}", flush=True)
    train_rows, val_rows, test_rows = store.rows("train"), store.rows("val"), store.rows("test")
    real_train = train_rows[~store.is_syn[train_rows]]

    pos_weight = None
    if cfg["loss"] == "weighted_bce":
        # computed on real train labels only, so synthetic data never changes the baseline weighting
        pos_weight = damped_pos_weight(store.labels[real_train], cfg.get("pos_weight_max", 20.0)).to(dev)
        print("pos_weight", dict(zip(LABELS, [round(float(w), 2) for w in pos_weight])), flush=True)
    lam_syn = float(cfg.get("lambda_syn", 1.0))

    model = build_classifier().to(dev).to(memory_format=torch.channels_last)
    bs, epochs = cfg.get("batch_size", 64), cfg.get("epochs", 8)
    steps_per_epoch = len(train_rows) // bs
    total_steps = args.max_steps or steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-4), weight_decay=cfg.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    scaler = torch.cuda.amp.GradScaler()
    g = torch.Generator(device=dev).manual_seed(cfg.get("seed", 0))
    mean, std, aug = store.mean, store.std, bool(cfg.get("augment", False))

    history, best, bad, step = [], -1.0, 0, 0
    for epoch in range(epochs):
        model.train()
        t0, wait, n_img, loss_sum = time.time(), 0.0, 0, 0.0
        tw = time.time()
        for x, y, s, _ in batch_iter(store, train_rows, bs, shuffle=True, seed=cfg.get("seed", 0) + epoch, drop_last=True):
            wait += time.time() - tw
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            sw = torch.where(s.to(dev), lam_syn, 1.0) if store.n_syn else None
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(to_input(x, mean, std, aug=aug, generator=g))
            loss = multilabel_bce(logits, y, pos_weight, sw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n_img += len(x)
            loss_sum += loss.item() if step % 50 == 0 else 0.0
            if step % 200 == 0:
                torch.cuda.synchronize()
                el = time.time() - t0
                print(f"ep {epoch} step {step} loss {loss.item():.4f} {n_img / el:.0f} img/s "
                      f"loader-wait {wait / el:.1%}", flush=True)
            if args.max_steps and step >= args.max_steps:
                torch.cuda.synchronize()
                el = time.time() - t0
                sizing = {"steps": step, "batch_size": bs, "img_per_s": n_img / el, "loader_wait_frac": wait / el,
                          "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                          "gpu": torch.cuda.get_device_name(), "steps_per_epoch": steps_per_epoch,
                          "proj_epoch_min": steps_per_epoch * bs / (n_img / el) / 60}
                print("SIZING", json.dumps(sizing), flush=True)
                (out_dir / "sizing.json").write_text(json.dumps(sizing, indent=2))
                return
            tw = time.time()
        train_time = time.time() - t0

        p_val = predict(model, store, val_rows, bs, dev, mean, std)
        ap = per_class_ap(store.labels[val_rows], p_val)
        val_map = float(np.nanmean(ap))
        rec = {"epoch": epoch, "val_macro_ap": val_map, "val_ap": dict(zip(LABELS, ap.tolist())),
               "train_min": train_time / 60, "img_per_s": n_img / train_time, "loader_wait_frac": wait / train_time,
               "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        history.append(rec)
        print(f"EPOCH {epoch} val macro AP {val_map:.4f} ({train_time / 60:.1f} min, {n_img / train_time:.0f} img/s)", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if val_map > best:
            best, bad = val_map, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= cfg.get("patience", 2):
                print(f"early stop at epoch {epoch}", flush=True)
                break

    ck = torch.load(out_dir / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    p_val = predict(model, store, val_rows, bs, dev, mean, std)
    p_test = predict(model, store, test_rows, bs, dev, mean, std)
    np.savez_compressed(out_dir / "preds.npz", val_p=p_val, val_y=store.labels[val_rows], val_rows=val_rows,
                        test_p=p_test, test_y=store.labels[test_rows], test_rows=test_rows)
    print(f"best epoch {ck['epoch']} val macro AP {best:.4f}; preds saved", flush=True)


if __name__ == "__main__":
    main()
