"""Denoising-process GIF per tail class for the website (decodes the latent after every DPM-Solver++ step).

Usage: PYTHONPATH=src python demo/make_gifs.py  -> website/assets/denoise_<class>.gif
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from medaug.generate import load_pipe
from medaug.paths import RUNS, pretty, tail_classes

OUT = Path(__file__).resolve().parents[1] / "website" / "assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=str(RUNS / "lora_sd15" / "step2000"))
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--size", type=int, default=192)  # 4 GIFs ~4.4 MB, keeps website < 15 MB
    args = ap.parse_args()
    dev = torch.device("cuda")
    pipe = load_pipe(args.lora, dev)
    sf = pipe.vae.config.scaling_factor
    OUT.mkdir(parents=True, exist_ok=True)
    for cls in tail_classes():
        frames = []

        def grab(p, step, t, kw):
            with torch.no_grad():
                im = p.vae.decode(kw["latents"] / sf).sample[0].float().mean(0)
            im = ((im.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            frames.append(np.asarray(Image.fromarray(im).resize((args.size, args.size), Image.BICUBIC)))
            return kw

        pipe(f"PA chest x-ray with {pretty(cls)}", num_inference_steps=args.steps, guidance_scale=args.guidance,
             generator=torch.Generator(dev).manual_seed(0), callback_on_step_end=grab,
             callback_on_step_end_tensor_inputs=["latents"])
        frames += [frames[-1]] * 8  # hold the final image
        path = OUT / f"denoise_{cls}.gif"
        imageio.mimsave(path, frames, duration=0.12, loop=0)
        print("wrote", path, len(frames), "frames", path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
