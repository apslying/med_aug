"""LoRA fine-tune of the Stable Diffusion v1.5 UNet on NIH train images (512x512, LoRA subset from split.py).

VAE latents and CLIP text embeddings are computed once and cached (proc/lora_cache.pt), so the training
loop only runs the UNet.

Usage:
  python -m medaug.lora_train --max-steps 2000 --out runs/lora_sd15
  python -m medaug.lora_train --sizing 50          # speed/memory only (random latents), writes sizing json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from medaug.gen_prompts import row_caption
from medaug.paths import FIGURES, LORA_SIZE, PROC, RUNS, pretty, tail_classes

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CACHE = PROC / "lora_cache.pt"


def load_components(dev):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    kw = dict(torch_dtype=torch.float16, variant="fp16")
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", **kw).to(dev)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", **kw).to(dev)
    text = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", **kw).to(dev)
    tok = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
    sched = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    for m in (unet, vae, text):
        m.requires_grad_(False)
    return unet, vae, text, tok, sched


@torch.no_grad()
def encode_text(text, tok, captions, dev, bs=64):
    out = []
    for i in range(0, len(captions), bs):
        ids = tok(captions[i:i + bs], padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(dev)
        out.append(text(ids)[0].half())
    return torch.cat(out)


@torch.no_grad()
def build_cache(vae, text, tok, dev, bs=16):
    meta = pd.read_parquet(PROC / "meta.parquet")
    rows = meta[meta["lora_idx"] >= 0].sort_values("lora_idx")
    n = len(rows)
    assert (rows["lora_idx"].values == np.arange(n)).all(), "lora_idx must be 0..n-1 (memmap row order)"
    imgs = np.memmap(PROC / "img512_lora.u8", dtype=np.uint8, mode="r", shape=(n, LORA_SIZE, LORA_SIZE))
    captions = [row_caption(r) for _, r in rows.iterrows()]
    uniq = sorted(set(captions))
    pos = {c: i for i, c in enumerate(uniq)}
    cap_idx = torch.tensor([pos[c] for c in captions])
    t0 = time.time()
    means, stds = [], []
    for i in range(0, n, bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(dev).half()
        x = (x / 127.5 - 1).unsqueeze(1).expand(-1, 3, -1, -1)
        d = vae.encode(x).latent_dist
        means.append(d.mean.half().cpu()); stds.append(d.std.half().cpu())
    print(f"VAE-encoded {n} images in {time.time() - t0:.0f}s", flush=True)
    emb = encode_text(text, tok, uniq, dev).cpu()
    cache = {"lat_mean": torch.cat(means), "lat_std": torch.cat(stds), "cap_idx": cap_idx,
             "text_emb": emb, "captions": uniq, "files": rows["file"].tolist()}
    torch.save(cache, CACHE)
    print(f"cache: {n} images, {len(uniq)} unique captions -> {CACHE}", flush=True)
    return cache


def add_lora(unet, rank):
    from peft import LoraConfig
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # trainable LoRA weights in fp32, frozen base stays fp16
    return params


def save_lora(unet, out_dir):
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(out_dir, unet_lora_layers=sd, safe_serialization=True)


def load_lora(unet, lora_dir):
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import set_peft_model_state_dict
    sd, _ = StableDiffusionPipeline.lora_state_dict(lora_dir)
    sd = convert_unet_state_dict_to_peft({k[len("unet."):]: v for k, v in sd.items() if k.startswith("unet.")})
    res = set_peft_model_state_dict(unet, sd, adapter_name="default")
    unexpected = getattr(res, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(f"unexpected LoRA keys when resuming: {unexpected[:5]}")
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()


@torch.no_grad()
def sample_grid(unet, vae, text, tok, dev, path, n_per_class=4, guidance=5.0, seed=0):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    from PIL import Image
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL, unet=unet, vae=vae, text_encoder=text, tokenizer=tok, safety_checker=None,
        requires_safety_checker=False, torch_dtype=torch.float16, variant="fp16").to(dev)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_slicing()  # decoding 16x512^2 in one batch OOMed on T4 next to the training state
    was_training = unet.training
    unet.eval()
    ims = []
    for k, c in enumerate(tail_classes()):  # one class per call keeps peak memory low
        g = [torch.Generator(dev).manual_seed(seed + k * n_per_class + i) for i in range(n_per_class)]
        # autocast: LoRA weights are fp32 while the frozen base is fp16
        with torch.autocast("cuda", dtype=torch.float16):
            ims.append(pipe([f"PA chest x-ray with {pretty(c)}"] * n_per_class, num_inference_steps=25,
                            guidance_scale=guidance, generator=g, output_type="np").images)
    ims = np.concatenate(ims)
    unet.train(was_training)
    del pipe
    torch.cuda.empty_cache()
    ims = (ims.mean(-1) * 255).round().astype(np.uint8)  # grayscale
    rows = [np.concatenate([np.asarray(Image.fromarray(im).resize((192, 192))) for im in ims[r * n_per_class:(r + 1) * n_per_class]], 1)
            for r in range(len(tail_classes()))]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    print(f"grid saved {path} (rows: {tail_classes()})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--sizing", type=int, default=0, help="run N steps on random latents, report speed/memory")
    ap.add_argument("--out", default=str(RUNS / "lora_sd15"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="LoRA dir saved at step N (e.g. .../step1000); AdamW state restarts")
    ap.add_argument("--resume-step", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    unet, vae, text, tok, sched = load_components(dev)
    print(f"loaded SD components in {time.time() - t0:.0f}s", flush=True)
    if args.sizing:
        n = 64
        cache = {"lat_mean": torch.randn(n, 4, 64, 64).half(), "lat_std": torch.full((n, 4, 64, 64), 0.01).half(),
                 "cap_idx": torch.zeros(n, dtype=torch.long),
                 "text_emb": encode_text(text, tok, ["PA chest x-ray with hernia"], dev).cpu()}
        # VAE throughput, to project the cache-building time
        x = torch.zeros(16, 3, LORA_SIZE, LORA_SIZE, device=dev, dtype=torch.float16)
        vae.encode(x); torch.cuda.synchronize(); tv = time.time()
        for _ in range(3):
            vae.encode(x)
        torch.cuda.synchronize()
        vae_img_s = 48 / (time.time() - tv)
    else:
        cache = torch.load(CACHE) if CACHE.exists() else build_cache(vae, text, tok, dev)
    lat_mean, lat_std = cache["lat_mean"].to(dev), cache["lat_std"].to(dev)
    cap_idx, text_emb = cache["cap_idx"].to(dev), cache["text_emb"].to(dev)
    sf = vae.config.scaling_factor
    vae.to("cpu"); text.to("cpu"); torch.cuda.empty_cache()

    params = add_lora(unet, args.rank)
    if args.resume:
        load_lora(unet, args.resume)
        print(f"resumed LoRA weights from {args.resume} at step {args.resume_step} (fresh optimizer state)", flush=True)
        sample_grid(unet, vae.to(dev), text.to(dev), tok, dev, FIGURES / f"lora_grid_step{args.resume_step}.png")
        vae.to("cpu"); text.to("cpu"); torch.cuda.empty_cache()
    if not args.no_grad_ckpt:
        unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler()
    n = len(lat_mean)
    total = args.sizing or args.max_steps
    g = torch.Generator(dev).manual_seed(args.seed)
    log, t_start, t_eval = [], time.time(), 0.0
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.resume_step + 1, total + 1):
        for _ in range(args.grad_accum):
            idx = torch.randint(0, n, (args.batch_size,), device=dev, generator=g)
            lat = (lat_mean[idx].float() + lat_std[idx].float() * torch.randn(lat_mean[idx].shape, device=dev, generator=g)) * sf
            noise = torch.randn(lat.shape, device=dev, generator=g)
            t = torch.randint(0, sched.config.num_train_timesteps, (args.batch_size,), device=dev, generator=g)
            noisy = sched.add_noise(lat, noise, t)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = unet(noisy.half(), t, text_emb[cap_idx[idx]]).sample
            loss = F.mse_loss(pred.float(), noise) / args.grad_accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == total:
            el = time.time() - t_start - t_eval
            rec = {"step": step, "loss": float(loss) * args.grad_accum, "steps_per_s": (step - args.resume_step) / el}
            log.append(rec)
            print(json.dumps(rec), flush=True)
        if not args.sizing and (step % args.save_every == 0 or step == total):
            te = time.time()
            save_lora(unet, out / f"step{step}")
            sample_grid(unet, vae.to(dev), text.to(dev), tok, dev, FIGURES / f"lora_grid_step{step}.png")
            vae.to("cpu"); text.to("cpu"); torch.cuda.empty_cache()
            (out / "train_log.json").write_text(json.dumps(log, indent=1))
            t_eval += time.time() - te

    el = time.time() - t_start
    if args.sizing:
        res = {"steps": total, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
               "grad_ckpt": not args.no_grad_ckpt, "steps_per_s": total / el,
               "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "gpu": torch.cuda.get_device_name(),
               "vae_encode_img_per_s": vae_img_s, "proj_2000_steps_min": 2000 / (total / el) / 60}
        print("SIZING", json.dumps(res), flush=True)
        (out / "sizing.json").write_text(json.dumps(res, indent=2))
    else:
        print(f"done {total} steps in {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
