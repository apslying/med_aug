"""Image sprites for the interactive website (website/assets/sprites/*.jpg + website/assets/tiles.json).

Usage: PYTHONPATH=src python website/make_tiles.py   (reads scratch data; run via scripts/14_web_tiles.sbatch)

Few large sprite sheets instead of many small files (home quota is 10k files). Every sheet is a grid of equal
square tiles; tiles.json records tile size, grid shape and what each tile shows.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

from medaug.paths import FIGURES, IMG_SIZE, LABELS, N_IMAGES, PROC, SYNTH, pretty, tail_classes

WEB = Path(__file__).resolve().parent
OUT = WEB / "assets" / "sprites"
TILE = 256


def to_tile(im, size=TILE):
    im = np.asarray(im)
    if im.ndim == 3:
        im = im.mean(-1)
    return Image.fromarray(im.astype(np.uint8)).resize((size, size), Image.BICUBIC)


def save_sheet(tiles, cols, name, size=TILE, quality=85):
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("L", (cols * size, rows * size), 0)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * size, (i // cols) * size))
    sheet.save(OUT / f"{name}.jpg", quality=quality, optimize=True)
    return {"file": f"assets/sprites/{name}.jpg", "tile": size, "cols": cols, "rows": rows, "n": len(tiles)}


def denoise_sheets():
    """GIF frames -> one strip per class (duplicate hold frames at the end are dropped)."""
    out = {}
    for c in tail_classes():
        gif = WEB / "assets" / f"denoise_{c}.gif"
        if not gif.exists():
            print("skip denoise", c)
            continue
        frames = [np.asarray(f.convert("L")) for f in ImageSequence.Iterator(Image.open(gif))]
        while len(frames) > 1 and np.array_equal(frames[-1], frames[-2]):
            frames.pop()
        size = frames[0].shape[0]
        out[c] = save_sheet([to_tile(f, size) for f in frames], len(frames), f"denoise_{c}", size)
    return out


def quiz_sheet(n=3, seed=0):
    """Real training positives and synthetic images (calibrated-dedup filtered pool; unfiltered when the filter
    kept none, as for edema), shuffled. Answers live in tiles.json, not in file names."""
    import pandas as pd
    meta = pd.read_parquet(PROC / "meta.parquet")
    real = np.memmap(PROC / "img256.u8", dtype=np.uint8, mode="r", shape=(N_IMAGES, IMG_SIZE, IMG_SIZE))
    z = np.load(SYNTH / "filtered_calib.npz", allow_pickle=True)
    zu = np.load(SYNTH / "unfiltered.npz", allow_pickle=True)
    zt, zut = z["target_class"], zu["target_class"]
    rng = np.random.default_rng(seed)
    items = []
    for c in tail_classes():
        k = LABELS.index(c)
        for r in rng.choice(np.flatnonzero((meta["split"].values == "train") & (meta[c].values == 1)), n, replace=False):
            items.append((to_tile(real[r]), {"cls": c, "synthetic": False, "filtered": None}))
        cand = np.flatnonzero(zt == k)
        src, filtered = (z, True) if len(cand) >= n else (zu, False)
        if not filtered:
            cand = np.flatnonzero(zut == k)
        for s in rng.choice(cand, n, replace=False):
            items.append((to_tile(src["images"][s]), {"cls": c, "synthetic": True, "filtered": filtered}))
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    info = save_sheet([t for t, _ in items], 6, "quiz")
    info["items"] = [m for _, m in items]
    return info


def base_vs_lora_sheet(n=2, shard=0, size=320):
    """Same prompt and seed from the LoRA generator and from base SD v1.5: tiles alternate LoRA, base."""
    zl = np.load(SYNTH / f"raw_{shard:02d}.npz", allow_pickle=True)
    zb = np.load(SYNTH / f"base_{shard:02d}.npz", allow_pickle=True)
    assert (zl["seed"] == zb["seed"]).all() and (zl["prompt"] == zb["prompt"]).all(), "shards not paired"
    tiles, pairs = [], []
    for c in tail_classes():
        for j in np.flatnonzero(zl["target_class"] == LABELS.index(c))[:n]:
            tiles += [to_tile(zl["images"][j], size), to_tile(zb["images"][j], size)]
            pairs.append({"cls": c, "prompt": str(zl["prompt"][j])})
    info = save_sheet(tiles, 2, "base_vs_lora", size)
    info["pairs"] = pairs
    return info


def grid_png_sheet(src, name, tile):
    """Re-encode an existing square-tiled grid PNG (from lora_train.py / 07_guidance) as JPEG."""
    if not src.exists():
        print("skip", src)
        return None
    im = Image.open(src).convert("L")
    im.save(OUT / f"{name}.jpg", quality=85, optimize=True)
    return {"file": f"assets/sprites/{name}.jpg", "tile": tile, "cols": im.width // tile, "rows": im.height // tile}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tail = tail_classes()
    g = json.loads((WEB.parent / "results" / "guidance.json").read_text())
    tiles = {
        "classes": tail,
        "denoise": denoise_sheets(),
        "quiz": quiz_sheet(),
        "base_vs_lora": base_vs_lora_sheet(),
        # rows = guidance scales, cols = seeds 0-3 (see results/guidance.json "grids")
        "guidance": {c: grid_png_sheet(FIGURES / f"guidance_grid_{c}.png", f"guidance_{c}", 256) for c in tail},
        "guidance_scales": [3, 4, 5, 7],
        "guidance_chosen": g["guidance"],
        # rows = tail classes in order, cols = 4 seeds (lora_train.sample_grid)
        "lora_steps": {s: grid_png_sheet(FIGURES / f"lora_grid_step{s}.png", f"lora_step{s}", 192) for s in (1000, 2000)},
    }
    (WEB / "assets" / "tiles.json").write_text(json.dumps(tiles, indent=1))
    size = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"wrote {len(list(OUT.iterdir()))} sprites, {size / 1e6:.1f} MB; classes {[pretty(c) for c in tail]}")


if __name__ == "__main__":
    main()
