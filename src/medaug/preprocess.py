"""Stream the 12 NIH tars (no extraction to disk) into uint8 memmaps:
  proc/img256.u8        [N_IMAGES, 256, 256]  (row = meta.parquet row)
  proc/img512_lora.u8   [n_lora, 512, 512]    (row = meta.lora_idx)
  proc/done.npy         bool per row, to verify every image was written
  proc/norm.json        mean/std of train images (on the 256 grid, scaled to [0,1])

Usage: python -m medaug.preprocess --workers 12
"""
import argparse
import io
import json
import tarfile
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

from medaug.paths import IMG_SIZE, LORA_SIZE, N_IMAGES, PROC, RAW, RESULTS


def open_maps(mode, n_lora):
    m256 = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode=mode, shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    m512 = np.memmap(PROC / "img512_lora.u8", dtype=np.uint8, mode=mode, shape=(n_lora, LORA_SIZE, LORA_SIZE))
    return m256, m512


def to_gray8(img):
    """8-bit grayscale; 16-bit PNGs are rescaled by their max instead of being clipped by convert('L')."""
    if img.mode in ("I;16", "I;16B", "I"):
        arr = np.asarray(img, dtype=np.float32)
        return Image.fromarray((arr * (255.0 / max(arr.max(), 1.0))).astype(np.uint8))
    return img.convert("L")


def process_tar(args):
    tar_path, file_to_row, file_to_lora, n_lora = args
    m256, m512 = open_maps("r+", n_lora)
    written = []
    t0 = time.time()
    with tarfile.open(tar_path, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            name = member.name.rsplit("/", 1)[-1]
            row = file_to_row.get(name)
            if row is None:
                raise KeyError(f"{name} in {tar_path} not in metadata")
            img = to_gray8(Image.open(io.BytesIO(tf.extractfile(member).read())))
            m256[row] = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC, reducing_gap=2.0))
            lidx = file_to_lora.get(name, -1)
            if lidx >= 0:
                m512[lidx] = np.asarray(img.resize((LORA_SIZE, LORA_SIZE), Image.BICUBIC, reducing_gap=2.0))
            written.append(row)
    m256.flush(); m512.flush()
    print(f"{tar_path.name}: {len(written)} images in {time.time() - t0:.0f}s", flush=True)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    meta = pd.read_parquet(PROC / "meta.parquet")
    assert len(meta) == N_IMAGES
    n_lora = int((meta["lora_idx"] >= 0).sum())
    file_to_row = {f: i for i, f in enumerate(meta["file"])}
    file_to_lora = {f: int(l) for f, l in zip(meta["file"], meta["lora_idx"]) if l >= 0}
    open_maps("w+", n_lora)  # allocate files

    tars = sorted(RAW.glob("images_*.tar.gz"))
    assert len(tars) == 12, f"expected 12 tars, found {len(tars)}"
    done = np.zeros(N_IMAGES, dtype=bool)
    with Pool(args.workers) as pool:
        for rows in pool.imap_unordered(process_tar, [(t, file_to_row, file_to_lora, n_lora) for t in tars]):
            done[rows] = True
    np.save(PROC / "done.npy", done)
    missing = int((~done).sum())
    assert missing == 0, f"{missing} images missing after preprocessing"

    m256, _ = open_maps("r", n_lora)
    train_rows = np.flatnonzero(meta["split"].values == "train")
    sample = np.sort(np.random.default_rng(0).choice(train_rows, size=5000, replace=False))
    x = m256[sample].astype(np.float32) / 255.0
    norm = {"mean": float(x.mean()), "std": float(x.std()), "n_sample": 5000, "source": "train split only"}
    (PROC / "norm.json").write_text(json.dumps(norm))
    (RESULTS / "norm.json").write_text(json.dumps(norm, indent=2))
    print("norm", norm, "lora images", n_lora)


if __name__ == "__main__":
    main()
