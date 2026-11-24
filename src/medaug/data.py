"""In-RAM uint8 image store + batch iterator + GPU-side augmentation.

The whole 256x256 uint8 array (7.3 GB) is read into RAM once per job; batches are gathered by
fancy indexing in a background thread, so no DataLoader workers are needed. Augmentation runs on
the GPU on uint8 batches (one affine grid_sample per batch).
"""
import json
import math
import queue
import threading

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from medaug.paths import IMG_SIZE, LABELS, N_IMAGES, PROC, SYNTH

INPUT_SIZE = 224


class ImageStore:
    """Real images (+ optional synthetic images appended after them)."""

    def __init__(self, synth_file=None, synth_max_per_class=None, seed=0):
        self.meta = pd.read_parquet(PROC / "meta.parquet")
        self.images = np.fromfile(PROC / "img256.u8", dtype=np.uint8).reshape(N_IMAGES, IMG_SIZE, IMG_SIZE)
        self.labels = self.meta[LABELS].values.astype(np.float32)
        self.is_syn = np.zeros(N_IMAGES, dtype=bool)
        self.split = self.meta["split"].values
        norm = json.loads((PROC / "norm.json").read_text())
        self.mean, self.std = norm["mean"], norm["std"]
        self.n_syn = 0
        if synth_file:
            self._append_synthetic(SYNTH / synth_file, synth_max_per_class, seed)

    def _append_synthetic(self, path, max_per_class, seed):
        z = np.load(path)
        imgs, labs, target = z["images"], z["labels"].astype(np.float32), z["target_class"]
        if max_per_class:
            rng = np.random.default_rng(seed)
            keep = []
            for cls, cap in max_per_class.items():
                idx = np.flatnonzero(target == LABELS.index(cls))
                keep.append(rng.permutation(idx)[:cap])
            keep = np.sort(np.concatenate(keep))
            imgs, labs = imgs[keep], labs[keep]
        self.images = np.concatenate([self.images, imgs])
        self.labels = np.concatenate([self.labels, labs])
        self.is_syn = np.concatenate([self.is_syn, np.ones(len(imgs), dtype=bool)])
        self.split = np.concatenate([self.split, np.array(["train"] * len(imgs), dtype=object)])
        self.n_syn = len(imgs)

    def rows(self, split):
        return np.flatnonzero(self.split == split)


def batch_iter(store, rows, batch_size, shuffle, seed=0, drop_last=False, prefetch=6):
    """Yield (uint8 images [B,1,H,W] pinned, labels [B,14], is_syn [B]) in a background thread."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(rows) if shuffle else np.asarray(rows)
    n_full = len(order) // batch_size
    chunks = [order[i * batch_size:(i + 1) * batch_size] for i in range(n_full)]
    if not drop_last and len(order) % batch_size:
        chunks.append(order[n_full * batch_size:])
    q = queue.Queue(maxsize=prefetch)

    def worker():
        for idx in chunks:
            idx_sorted = np.sort(idx)
            x = torch.from_numpy(store.images[idx_sorted]).unsqueeze(1).pin_memory()
            y = torch.from_numpy(store.labels[idx_sorted]).pin_memory()
            s = torch.from_numpy(store.is_syn[idx_sorted])
            q.put((x, y, s, idx_sorted))
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


def to_input(x_u8, mean, std, aug=False, generator=None):
    """uint8 [B,1,256,256] on GPU -> normalized float [B,3,224,224] (channels_last)."""
    x = x_u8.float() / 255.0
    b = x.shape[0]
    if aug:
        x = _random_affine(x, generator)
        # brightness/contrast jitter of +-0.1
        c = 1 + (torch.rand(b, 1, 1, 1, device=x.device, generator=generator) * 0.2 - 0.1)
        br = 1 + (torch.rand(b, 1, 1, 1, device=x.device, generator=generator) * 0.2 - 0.1)
        m = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - m) * c + m) * br
        x = x.clamp(0, 1)
    else:
        x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False, antialias=True)
    x = (x - mean) / std
    return x.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def _random_affine(x, g):
    """RandomResizedCrop(scale 0.8-1, ratio 3/4-4/3) + rotation +-10 deg + hflip, output 224x224."""
    b, dev = x.shape[0], x.device
    u = lambda: torch.rand(b, device=dev, generator=g)
    scale = 0.8 + 0.2 * u()
    log_r = math.log(3 / 4) + (math.log(4 / 3) - math.log(3 / 4)) * u()
    ratio = torch.exp(log_r)
    w = torch.sqrt(scale * ratio).clamp(max=1.0)  # crop width as fraction of image
    h = torch.sqrt(scale / ratio).clamp(max=1.0)
    tx = (1 - w) * (2 * u() - 1)
    ty = (1 - h) * (2 * u() - 1)
    ang = (u() * 20 - 10) * math.pi / 180
    flip = torch.where(u() < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([w * cos * flip, -h * sin, tx], dim=1),
        torch.stack([w * sin * flip, h * cos, ty], dim=1),
    ], dim=1)
    grid = F.affine_grid(theta, (b, 1, INPUT_SIZE, INPUT_SIZE), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
