# plan.md — Controlled Generative Augmentation for Long-Tailed Multi-Label CXR Classification

You are a coding agent working **unattended in tmux on a TAMU HPRC Grace login node**.
Read this whole file, then `overview_gemini.md` (research design) and `instructor_reqs.md`
(deliverables), then `~/.claude/CLAUDE.md` (cluster rules — they override anything here).
Keep `PROGRESS.md` updated after each step; it is how you (after context compaction) and the
human know where things stand.

---

## 0. Hard rules (read twice)

1. **Login node = no heavy work.** You may run: editing, `git`, `python -c` imports, `--help`, tiny
   CSV inspection (<1 s), LaTeX compiles, `squeue`/`sacct`/`seff`/`showquota`/`myproject`.
   Everything else (env creation, downloads >100 MB, extraction, preprocessing, training,
   generation, filtering, eval) goes through **`sbatch`**. Never use `srun --pty` / `salloc`
   (interactive; you cannot drive them).
2. **Every job is based on `scripts/_template.sbatch`** (verified). Set `--time`, `--mem`,
   `--cpus-per-task`, `--account=132686317110` explicitly. Logs → `/scratch/user/hw987/logs/%x_%j.out`.
3. **`sbatch`/`scancel` are pre-approved — submit autonomously.** Before each submission, write one
   line in your message and in `PROGRESS.md`: *what*, *which GPU and why*, *expected time*. Chain
   dependent jobs with `--dependency=afterok:<id>` so the pipeline keeps moving without you.
   Only `scancel` jobs you submitted for this project.
   **Compute nodes have no direct internet:** every job that downloads anything must
   `module load WebProxy` (verified 2026-11-23: PyPI, PyTorch, HF, NIH Box, neurips.cc all reachable).
4. **GPU choice (20,000 SU total):** T4 (`gpu:t4:1`) → RTX 6000 (`gpu:rtx:1`) → A100
   (`gpu:a100:1`). Start at the smallest that fits per the estimates in §4; move up only after an
   actual OOM or if measured throughput would blow the schedule. 1 GPU per job. Record the GPU
   and the reason in `PROGRESS.md`.
5. **Storage:** code in `~/med_aug` only (home has a 10k-file limit, ~5.8k used — create < 300
   files here). Data, envs, caches, checkpoints, generated images, logs live on
   `/scratch/user/hw987`. Prefer a few large files (memmap / npz / tar shards) over many small ones.
   No recursive `find`/`du`/`ls -R` on scratch.
6. **Waiting for jobs:** start `scripts/wait_job.sh <jobid>` with `run_in_background: true`; you will
   be re-invoked when it exits. Don't poll in a tight loop. When it finishes: `sacct`, `seff`, read the
   `.out` log, record the result.
7. **Budget guard:** run `myproject` before the first GPU job and after each stage; log SUs used in
   `PROGRESS.md`. **Stop and ask the human if cumulative project usage passes 2,000 SU** or a
   single job would request > 12 GPU-hours.
8. **Git:** `git init`, create branch `dev`, never commit to `main`. **Local commits authorized: YES** —
   commit on `dev` after every completed task (short imperative message). Never push. Never commit
   data, checkpoints, logs.
9. **Don't invent facts.** Every number in the slides/report/website must come from
   `results/*.json` produced by code in this repo. If something wasn't run, say so in the text.
10. **Stop and ask the human** (write the question at the top of `PROGRESS.md` under
    `## BLOCKED` and in your message) when: data/model access needs credentials or a license
    click-through; compute nodes have no internet; the budget guard trips; a step fails twice for
    the same reason; a choice would change the scientific claim.

---

## 1. Targets (today = Mon 2026-11-23). Work as fast as possible; deadlines are limits, not pace.

Hard deadlines: **presentation Mon 11-30**, **submission Fri 12-04 23:59 CST** (human submits).
Targets below are aggressive on purpose — finish early, then use spare time for tier-B ablations.

| Target | Milestone |
|---|---|
| Mon 11-23 night | Smoke ✔, env job + download jobs submitted; write all `src/` code while they run |
| Tue 11-24 AM | Preprocess + split done; RTX test runs (§3 Stage 3/4) done; runs 1–3 and LoRA running **in parallel** |
| Tue 11-24 PM | Generation array + filtering done; runs 4–5 submitted |
| Wed 11-25 AM | All tier-A results + bootstrap CIs + figures |
| Wed 11-25 PM | Slides (Beamer + PPTX), report draft, website draft |
| Thu 11-26 – Fri 11-27 | Tier-B ablations, polish, demo GIF/video assets |
| **Sat 11-28 18:00 (latest)** | Slides final for rehearsal |
| **Thu 12-03 (latest)** | `submission.zip` built for human review |

Efficiency rules: never leave the GPU queue idle while you code — submit the next ready job first,
then write code. Run independent jobs concurrently (runs 1–3, LoRA, and later generation shards
are all independent). Use `--dependency=afterok` chains so the pipeline advances overnight. If
you are behind, cut tier-B items first, never the baselines or the honest evaluation.

---

## 2. Repository layout (create this)

```
~/med_aug/
  plan.md  PROGRESS.md  AGENT_KICKOFF.md  start_agent.sh  README.md  .gitignore
  env/requirements.txt
  configs/            # one YAML per run (run1_raw.yaml ... run5_bce_syn.yaml)
  src/medaug/         # data.py, split.py, losses.py, models.py, train.py, eval.py,
                      # gen_prompts.py, lora_train.py, generate.py, filter_biomedclip.py, metrics.py
  scripts/            # _template.sbatch, wait_job.sh, NN_<stage>.sbatch
  results/            # small JSON/CSV metric files (committed)
  figures/            # make_figures.py + generated PDF/PNG (small)
  report/             # NeurIPS LaTeX
  slides/             # Beamer LaTeX
  website/            # static index.html + style.css + assets/
  data -> /scratch/user/hw987/data/med_aug        (symlink, gitignored)
  runs -> /scratch/user/hw987/runs/med_aug        (symlink, gitignored)
```

Scratch layout: `$SCRATCH/data/med_aug/{raw,proc,synth}`, `$SCRATCH/runs/med_aug/<run>`,
`$SCRATCH/.conda/envs/medaug`, `$SCRATCH/logs`.

---

## 3. Stages

### Stage 0 — Smoke test — ✔ DONE 2026-11-23
Job 20666345 (T4, t001): GPU visible, but **no internet without a proxy**. Job 20666348 (CPU, with
`module load WebProxy`): PyPI, PyTorch index, HF, NIH Box, neurips.cc all HTTP 200.
→ All downloads/env builds run inside SLURM jobs with `module load WebProxy`. Go straight to Stage 1.

### Stage 1 — Environment (CPU job, `short`, 8 CPU, 16 GB, 1 h) — submit together with Stage 2.1 download
`scripts/01_make_env.sbatch`: `module load Miniforge3 WebProxy`, create conda env
`/scratch/user/hw987/.conda/envs/medaug` with Python 3.11, then `pip install -r env/requirements.txt`
(torch CUDA wheel from the PyTorch index). Verify `import torch, torchvision, diffusers, peft,
open_clip, sklearn` in the job. The package list in `env/requirements.txt` is pre-approved; ask
before adding any other dependency.

### Stage 2 — Data (CPU jobs, `medium`)
1. **Download NIH ChestX-ray14** to `$SCRATCH/data/med_aug/raw/`: 12 `images_*.tar.gz` (~42 GB),
   `Data_Entry_2017_v2020.csv`, `train_val_list.txt`, `test_list.txt`. Official source: the NIH
   Clinical Center Box folder (`https://nihcc.app.box.com/v/ChestXray-NIHCC`), which ships a
   `batch_download_zips.py` with direct links. **Verify the links work in the smoke test; don't
   guess URLs.** If Box fails, a Hugging Face mirror is acceptable only if file counts and the
   official split files match; record which source you used. Download the 12 tars **in parallel**
   (e.g. `xargs -P 6 curl` / `wget`), with `module load WebProxy`. (8 CPU, 8 GB, `medium`, 6 h limit.)
   Measure throughput in the first minutes from the log and record it.
2. **Preprocess without extracting 112k PNGs to disk**: stream each tar with `tarfile`, convert to
   grayscale, resize, write:
   - `proc/img256.u8` — `np.memmap` uint8 `[112120, 256, 256]` (~7.3 GB) for the classifier
     (random-crop to 224);
   - `proc/img512_lora.u8` — 512×512 for the LoRA training subset only (§3 Stage 4);
   - `proc/index.parquet` — row → filename, patient ID, 14 labels, view position, age, sex, split.
   (16 CPU, 32 GB, 4 h; parallelize per tar.)
3. **Patient split** (`split.py`, login-node OK — it's a CSV op): test = official `test_list.txt`
   untouched. From `train_val_list.txt`, `StratifiedGroupKFold(n_splits=5, shuffle=True,
   random_state=0)` grouped by patient ID, stratified on "patient has ≥1 of the tail-4 classes"
   (Hernia, Pneumonia, Fibrosis, Edema); fold 0 = val. **Assert zero patient overlap** across
   train/val/test and log per-class positive counts per split to `results/split_stats.json`.
   Confirm from train counts that these four really are the rarest (expected: Hernia < Pneumonia <
   Fibrosis/Edema); if the bottom 4 differ, use the true bottom 4 and note it.
4. Normalization stats computed on **train only**.

### Stage 3 — Classifier + baselines (runs 1–3)
Code: DenseNet-121 (torchvision, ImageNet weights), 14 sigmoid outputs, 224×224, AdamW lr 1e-4,
cosine schedule, AMP (fp16), `channels_last`, batch 64, max **8 epochs**, early stop on **val macro
PR-AUC** (patience 2), seed 0. Do augmentation on GPU on uint8 batches (cheap) so the CPU loader
isn't the bottleneck; DataLoader reads the memmap (num_workers = cpus-1, `pin_memory`,
`persistent_workers`). Save best checkpoint + val/test probabilities (`.npz`) to `runs/<run>/`.

| Run | Loss | Augmentation | Synthetic |
|---|---|---|---|
| 1 raw | BCE | none (resize + normalize) | – |
| 2 aug | BCE | RandomResizedCrop(0.8–1), rot ±10°, hflip, brightness/contrast 0.1 | – |
| 3 imb | Weighted BCE, `pos_weight = sqrt(n_neg/n_pos)` clamped ≤ 20 (train counts) | as run 2 | – |
| 4 ours | as run 3 | as run 2 | filtered synthetic tail-4 |
| 5 syn-only | BCE | as run 2 | filtered synthetic tail-4 (isolates synthesis effect; tier A if time allows, else B) |

**GPU sizing test (required, before any full run):** submit one short **RTX 6000** job
(`gpu:rtx:1`, 8 CPU, 32 GB, 20 min limit) running `train.py --max-steps 200` (run-2
config) *and*, in the same job, `lora_train.py --max-steps 50` (Stage 4). Log: images/s (or
steps/s), data-loader wait fraction, `torch.cuda.max_memory_allocated()`.
**Downgrade rule:** project T4 time as RTX time × 2.0 (T4 has ~half the fp16 tensor throughput; correct
this factor with the first real T4 job's measured speed). Use **T4** for a job if peak memory ≤ 13 GB
**and** projected T4 wall time ≤ 3 h; otherwise keep **RTX 6000**. Exception for speed: the job on the
critical path (LoRA → generation → run 4) may stay on RTX if the T4 projection would add > 2 h to the
critical path — write the reason in `PROGRESS.md`. Decide separately for the classifier and for LoRA.
Then submit runs 1–3 **simultaneously** as three separate jobs (3 h limit each).
Write `train.py` so a config YAML fully specifies a run.

### Stage 4 — Generative model (in parallel with Stage 3)
1. **Model access (checked 2026-11-23).**
   - **RoentGen-v2** (`stanfordmimi/RoentGen-v2`, MIT license, SD-2.1 based, diffusers format) is
     **gated**: HF auto-approves, but the form requires confirming you are **credentialed for
     MIMIC-CXR on PhysioNet** and agreeing to non-commercial use. Original RoentGen (v1) is not on
     HF. → Use RoentGen-v2 **only if** `PROGRESS.md` says the human has a PhysioNet MIMIC-CXR
     credential, accepted the gate, and put an HF token at `~/.cache/huggingface/token`
     (or `$HF_TOKEN`). Never click through the gate yourself.
   - **Default / fallback (ungated, verified):** `stable-diffusion-v1-5/stable-diffusion-v1-5`
     (creativeml-openrail-m) + LoRA fine-tuned on NIH train. Start with this immediately so the
     pipeline never waits on access; if RoentGen-v2 access arrives, run it as the tier-B
     "domain-pretrained generator" comparison. Report honestly which base model was used.
2. **LoRA fine-tune on NIH train only** (`lora_train.py` with `diffusers` + `peft`, UNet LoRA rank 16,
   512×512, lr 1e-4, fp16, gradient checkpointing, batch 4 via grad accumulation, **2,000 steps**
   — save a checkpoint at 1,000 and generate a 16-image grid from it; stop early if it already looks right).
   Precompute VAE latents and text embeddings once (in the preprocessing job or a first LoRA step) so
   training only runs the UNet — this roughly halves LoRA time.
   Training set: all tail-4-positive train images + an equal-sized random sample of other train
   images (so the model learns NIH style broadly). Captions built from labels + view, same template as
   generation prompts. GPU: decided by the RTX sizing test (Stage 3). Budget ≤ 3 h.
3. **Prompts** (`gen_prompts.py`, train split only): for each tail class, sample real positive train
   rows and use their actual co-occurring labels + view position, e.g.
   `"PA chest x-ray with hernia and cardiomegaly"`. Store prompt ↔ intended label vector.
4. **Generation** (`generate.py`): DPM-Solver++ 25 steps, guidance 4–7 (pick by a 16-image visual
   check per class saved as a grid in `figures/`), 512→ downsample to 256 for storage in
   `synth/raw_*.npz` shards (≤ 2,000 images/shard). Targets (after filtering, ≈ 2–3× real train count,
   capped): Hernia ~300, Pneumonia/Fibrosis/Edema ~1,000 each → overgenerate ×1.5 ≈ 5,000 images.
   Batch size 8–16 per pipeline call, fp16, `enable_attention_slicing` only if OOM. Use a **SLURM job
   array of ~8 tasks** (`gpu:t4:1` each, 1 h limit) so wall time is ~30–45 min instead of hours —
   same SUs, 8× faster. Task 0 logs seconds/image in its first minute; record it.
5. **Filtering** (`filter_biomedclip.py`, one T4 job, < 1 h): BiomedCLIP
   (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` via `open_clip`).
   (a) Fidelity: keep if `sim(img, "chest x-ray showing <class>") − sim(img, "normal chest x-ray, no
   finding") > τ`; pick τ per class so that ≥ 85 % of **real val positives** pass. (b) Diversity:
   greedy dedup — drop an image if cosine similarity to an already-kept one > 0.95. Save kept set as
   `synth/filtered.npz` + `results/filter_stats.json` (counts in/out per class, τ).
   Also keep the unfiltered set (for the tier-B ablation).
6. Synthetic labels = the prompt's intended label vector. Mixing: concatenate with real train; a
   per-sample flag `is_syn` lets the loss apply λ_syn (default 1.0; use 0.5 if val PR-AUC drops).

### Stage 5 — Runs 4 (+5) and evaluation
`eval.py` on the **same real test set** for every run, outputs `results/<run>.json` and a combined
`results/summary.csv`:
- **Primary:** macro PR-AUC (14) and Tail-4 PR-AUC (mean of AP over the 4 tail classes), per-class AP.
- **Secondary:** macro AUROC.
- **Clinical:** sensitivity at 95 % specificity per tail class (threshold picked on **val**, applied
  on test; report test spec too — use the function in `overview_gemini.md`, but guard the case where
  no threshold reaches FPR ≤ 0.05); val-tuned macro F1 (per-class threshold maximizing F1 on val).
- **Reliability:** ECE (15 bins) per class, macro-averaged.
- **Uncertainty:** 1,000× patient-level bootstrap 95 % CIs on test for macro PR-AUC, Tail-4 PR-AUC,
  and the per-tail-class AP difference (run 4 vs run 3). CPU job (`short`, 16 CPU).
Don't claim a "win" if the CI of the difference includes 0 — say "no significant difference".

### Stage 6 — Ablations (tier B, only if on schedule after slides are done)
In priority order, each = one extra classifier run (T4):
1. Run 4 **without** BiomedCLIP filtering (same image count, random subset of unfiltered).
2. Ratio sweep: +1× / +3× real tail count (run 4 is ~+2–3×).
3. Base vs LoRA-adapted generator (needs a second generation pass; skip if short on time).
4. Seeds 1–2 for runs 3 and 4 (variance estimate).

---

## 4. Compute estimates & critical path (rough guesses — replace with measured numbers)

| Job | Partition / GPU | Why | Est. wall time |
|---|---|---|---|
| smoke | ✔ done | | |
| env | short (CPU) | conda/pip solve | ~20–40 min (parallel with download) |
| download | medium (CPU) | network bound, 12 tars in parallel | ~0.5–2 h (**unknown — biggest risk**) |
| preprocess | medium (CPU, 32c) | decode 112k PNGs, one process per tar | ~20–40 min |
| RTX sizing test | gpu / rtx | decides T4 vs RTX | ~15 min |
| classifier ×3 (runs 1–3, parallel) | per sizing test (likely T4) | DenseNet-121 @224 AMP ≈ 4–6 GB | ~0.5–1.5 h each, concurrent |
| LoRA SD (parallel with runs 1–3) | per sizing test | ~10–14 GB w/ grad ckpt | ~1–2 h |
| generation (8-task array) | gpu / t4 ×8 | ~1.5–3 s/img fp16, batched | ~30–45 min wall |
| filtering | gpu / t4 | ViT-B/16 inference | ~10 min |
| runs 4–5 (parallel) | as runs 1–3 | | ~0.5–1.5 h |
| bootstrap eval | short (CPU) | numpy | ~10 min |

**Critical path:** download → preprocess → LoRA → generation → filter → run 4 → eval
≈ **5–8 h of compute** plus queue waits, so all tier-A results are feasible within ~24 h of
starting. Everything else (runs 1–3, env, code writing, slide skeletons) must overlap with it.

---

## 5. Deliverables (all human-editable, all built from `results/` + `figures/`)

Get figures from `figures/make_figures.py` (matplotlib → PDF for LaTeX, PNG for web): pipeline
diagram (TikZ or simple matplotlib/graphviz-free drawing), class-frequency bar chart (log scale),
per-class AP bar chart (runs 1–4/5), tail-4 sensitivity@95 %spec chart, synthetic sample grid
(real vs synthetic per tail class), filter-score histogram, calibration plot.

**LaTeX:** `module load GCC/13.2.0 texlive/20230313` (light compile — OK on login node; check
`which latexmk`, else `pdflatex`+`bibtex` ×2).

**Grading rubric** (fetched 2026-11-23 → `docs/rubric.csv`; read it). What it rewards, and what
you must therefore produce:
- *Presentation (25):* time management (fit in 8 min), motivation, **competitive baselines +
  comprehensive related work that positions the contribution**, well-justified method, **thorough
  experiments incl. ablations with clear tables/figures and interpretation**, conclusion & discussion.
- *Code (3):* runnable, clean, **plus a running demo (video)** → write `demo/demo.py` (loads a
  trained checkpoint, generates 4 synthetic tail-class images from a prompt, classifies 4 real test
  images, prints/plots results; runs in < 2 min on 1 T4) and `demo/RECORD_DEMO.md` with exact steps
  for the human to screen-record it. You can't record video yourself; say so in PROGRESS.md.
- *Report (12) / Blog = website (10):* blog weights **demo integration at 4/10** → the website must
  embed a demo: an animated GIF of the denoising process for each tail class (`imageio`), a real-vs-
  synthetic image comparison, and a placeholder `<video>` slot for the human's screen recording.
  Writing must not read "GPT-like": concrete, specific, no filler, no hype words.

1. **Slides — two editable versions from the same outline `slides/outline.md`:**
   - `slides/slides.tex` (Beamer, 16:9) → `slides/slides.pdf`;
   - `slides/slides.pptx` built by `slides/make_pptx.py` (`python-pptx`, 16:9, real text boxes and
     native tables — not one image per slide — so the human can edit text in PowerPoint).
   ~10 content slides for 8 min: title; problem (long tail, figure); research question; related work
   & positioning; pipeline; data split & no-leakage; baselines ladder; main results table; tail-4
   per-class + sens@95spec; synthetic examples + filtering; ablations (or "limitations / not yet
   run"); conclusion; backup slides. Speaker notes in both (`\note{}` / PPTX notes) plus
   `slides/speaker_notes.md` with a ~60-word script per slide (≈ 8 min total).
2. **Report — `report/main.tex`**, NeurIPS style, ≤ 6 pages excl. references, sections: Abstract,
   Introduction, Related Work, Method, Experiments, Conclusion (+ Limitations: NLP label noise,
   synthetic label = prompt label, single seed, base-model choice). The instructor's Overleaf
   template is private: use the **official NeurIPS 2025 style files** (or the most recent you can
   download from neurips.cc; verify the URL works, don't guess) in `report/`, and add a note at the
   top of `main.tex`: "Paste into a copy of the course Overleaf template if it differs." Use
   `\usepackage[preprint]{neurips_2025}` or the final option the instructor prefers (ask in PROGRESS.md).
   `report/refs.bib`: CheXNet, NIH ChestX-ray14 (Wang et al. 2017), RoentGen (Chambon et al.), Stable
   Diffusion (Rombach et al. 2022), LoRA (Hu et al.), BiomedCLIP (Zhang et al.), Focal loss (Lin et
   al.), ASL (Ridnik et al.), class-balanced loss (Cui et al.). **Get BibTeX from the publisher /
   arXiv, never write citation details from memory.**
3. **Website — `website/index.html` + `website/style.css` + `website/assets/`**: single static page,
   no build step, no JS framework, written as a blog post (intro → method → results → discussion),
   not a copy of the paper: title, authors (Hengyi Wu), abstract, pipeline figure, demo section
   (denoising GIFs, real-vs-synthetic comparison, `<video>` placeholder), key results table and
   figures with captions, limitations, links (report PDF, slides PDF/PPTX, code). Works when opened locally; deployable
   on GitHub Pages (the human pushes). Keep total < 15 MB.
4. **`README.md`**: how to reproduce each stage (sbatch commands in order), env, data source.
5. **`submission.zip`** (Dec 3) via `scripts/make_submission.sh`: report PDF + LaTeX source, slides
   PDF + source, website folder, source code (`src/`, `scripts/`, `configs/`, `env/`, `demo/`), `results/`,
   `figures/`, `README.md`, `LINKS.md` (website URL / repo URL placeholders for the human). **No data,
   checkpoints, or synthetic image shards.** Store the zip on scratch and tell the human the path.

---

## 6. Priority if time runs out

Tier A (must): Stages 0–3, runs 1–4, Stage 5 eval with CIs, slides, report, website, zip.
Tier B (nice): run 5, ablations in §3 Stage 6, extra seeds, RoentGen if fallback was used.

---

## 7. PROGRESS.md format

```
## BLOCKED            <- empty unless you need the human
## Status             <- stage, what's running (job IDs), next step
## SU ledger          <- date, myproject output, delta
## Jobs               <- id | name | GPU | why this GPU | elapsed | MaxRSS | state
## Decisions/deviations from plan.md
## Results so far     <- headline numbers with pointer to results/*.json
```

## 8. Known uncertainties (resolve or escalate; don't paper over)

Resolved 2026-11-23: compute-node internet (yes, via `module load WebProxy`); RoentGen-v2 is
gated on MIMIC-CXR credentialing (human decides); SD v1.5 mirror is ungated and available;
rubric fetched to `docs/rubric.csv`.

Still open:
- Exact NIH Box download links / reliability and download speed through the proxy.
- Actual T4 vs RTX throughput/memory (the RTX sizing test decides).
- The instructor's Overleaf template is private (HTTP 403) — use official NeurIPS style.
- SU charge rates per GPU type — read from `myproject` deltas instead of assuming (sbatch only
  reports CPU SUs).
- Demo video must be recorded by the human.
