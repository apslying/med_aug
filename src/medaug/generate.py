"""Generate synthetic tail-class CXRs with SD v1.5 + the NIH LoRA (DPM-Solver++ 25 steps).

Shard mode (SLURM array): python -m medaug.generate --lora runs/lora_sd15/step2000 --shard $SLURM_ARRAY_TASK_ID --n-shards 8
  -> synth/raw_<shard>.npz: images uint8 [n,256,256], labels [n,14], target_class (LABELS index), prompt, seed
Guidance check: python -m medaug.generate --lora ... --guidance-grid 3 4 5 7
  -> figures/guidance_grid_<class>.png (rows = guidance, 4 images each)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from medaug.paths import FIGURES, IMG_SIZE, LABELS, RESULTS, SYNTH, pretty, tail_classes

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def load_pipe(lora_dir, dev):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False)
    if lora_dir:
        pipe.load_lora_weights(lora_dir)
        pipe.fuse_lora()
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()  # decode one image at a time: avoids the 4 GiB group_norm spike seen on T4
    return pipe.to(dev)


def run(pipe, prompts, seeds, guidance, dev, steps=25):
    g = [torch.Generator(dev).manual_seed(int(s)) for s in seeds]
    ims = pipe(list(prompts), num_inference_steps=steps, guidance_scale=guidance, generator=g, output_type="np").images
    gray = (ims.mean(-1) * 255).round().clip(0, 255).astype(np.uint8)
    return np.stack([np.asarray(Image.fromarray(im).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC, reducing_gap=2.0))
                     for im in gray])


def guidance_grid(pipe, scales, dev, n=4):
    FIGURES.mkdir(exist_ok=True)
    for cls in tail_classes():
        prompt = f"PA chest x-ray with {pretty(cls)}"
        rows = [np.concatenate(list(run(pipe, [prompt] * n, range(n), gs, dev)), 1) for gs in scales]
        Image.fromarray(np.concatenate(rows, 0)).save(FIGURES / f"guidance_grid_{cls}.png")
        print(f"guidance grid {cls}: rows = {scales}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None, help="LoRA dir (None = base SD v1.5)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--guidance", type=float, default=None, help="default: results/guidance.json or 5.0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--guidance-grid", type=float, nargs="*")
    ap.add_argument("--tag", default="raw", help="output prefix, e.g. raw or base")
    args = ap.parse_args()
    dev = torch.device("cuda")
    pipe = load_pipe(args.lora, dev)
    if args.guidance_grid:
        guidance_grid(pipe, args.guidance_grid, dev)
        return

    gs = args.guidance
    if gs is None:
        gfile = RESULTS / "guidance.json"
        gs = json.loads(gfile.read_text())["guidance"] if gfile.exists() else 5.0
    prompts = pd.read_parquet(SYNTH / "prompts.parquet")
    part = prompts.iloc[args.shard::args.n_shards]
    print(f"shard {args.shard}/{args.n_shards}: {len(part)} images, guidance {gs}", flush=True)
    out, t0 = [], time.time()
    for i in range(0, len(part), args.batch_size):
        b = part.iloc[i:i + args.batch_size]
        out.append(run(pipe, b["prompt"], b["seed"], gs, dev))
        if i == 0 or (i // args.batch_size) % 20 == 0:
            done = i + len(b)
            print(f"{done}/{len(part)}  {(time.time() - t0) / done:.2f} s/img", flush=True)
    imgs = np.concatenate(out)
    SYNTH.mkdir(parents=True, exist_ok=True)
    path = SYNTH / f"{args.tag}_{args.shard:02d}.npz"
    np.savez(path, images=imgs, labels=part[LABELS].values.astype(np.uint8),
             target_class=np.array([LABELS.index(c) for c in part["target_class"]], dtype=np.int16),
             prompt=np.asarray(part["prompt"].tolist(), dtype=str), seed=part["seed"].values,
             guidance=np.float32(gs), lora=str(args.lora))
    print(f"saved {path} ({len(imgs)} images, {(time.time() - t0) / len(imgs):.2f} s/img)", flush=True)


if __name__ == "__main__":
    main()
