## BLOCKED
- (Human, non-blocking) RoentGen-v2 is gated on MIMIC-CXR PhysioNet credentialing. If you are
  credentialed, accept the gate at https://huggingface.co/stanfordmimi/RoentGen-v2, save an HF token,
  and write "RoentGen-v2: ACCESS OK" here. Until then the agent uses SD v1.5 + LoRA.

## NEXT TASK (set by human 2026-11-24) — DONE 03:18 (env job 20673491 COMPLETED, import check passed)
Fix the env by installing **Miniconda** on scratch and rebuilding `medaug` with it.
- Install inside an sbatch job (CPU, `short`, `module load WebProxy`), NOT on the login node:
  download `https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh` to `$SCRATCH/.cache`,
  install with `bash Miniconda3-latest-Linux-x86_64.sh -b -p /scratch/user/hw987/miniconda3`
  (never under /home — file quota). Do not run `conda init` / edit ~/.bashrc; call
  `/scratch/user/hw987/miniconda3/bin/conda` by path in scripts.
- **The human pre-authorizes accepting the Miniconda license and the Anaconda channel Terms of Service
  and answering "yes" to any installer/conda prompt** (`-b`, `-y`, `conda tos accept ...`,
  or `CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes`). Do not stop to ask about these.
- Keep `~/.condarc` pkgs/envs dirs on scratch. Remove the broken env
  (`/scratch/user/hw987/.conda/envs/medaug`) and recreate it with the Miniconda conda (python 3.11).
- Real cause of job 20666719's failure: unpinned `transformers` resolved to 5.24.0, which crashes on import
  with torch 2.5.1 (`NameError: name 'nn' is not defined` in transformers/distributed/pipeline_parallel.py).
  Pin transformers/diffusers/peft/accelerate in env/requirements.txt to versions compatible with
  torch 2.5.1 (e.g. transformers 4.4x, diffusers 0.3x, peft 0.1x) — pinning existing listed packages is OK.
- Update scripts/01_make_env.sbatch accordingly, resubmit, verify the import check passes, record in Jobs table.

## ALL DONE (2026-11-24 08:55)
Agent work is complete; everything is committed on `dev` (not pushed).
- Draft submission zip: `/scratch/user/hw987/med_aug_submission.zip` (13.6 MB, 176 files; no data/checkpoints).
  Rebuild after your edits with `bash scripts/make_submission.sh`.
- Deliverables: `report/main.pdf` (NeurIPS 2025 style, 6 pp incl. refs), `slides/slides.pdf` (Beamer, 13 pp) and
  `slides/slides.pptx` (editable, 12 slides, notes in `slides/speaker_notes.md`), `website/index.html` (7.9 MB).
- Headline: over 4 seeds, filtered synthetic images change tail-4 PR-AUC by +0.004 [−0.007, +0.014] → no reliable benefit.

**Human TODO**
1. Record the demo video (`demo/RECORD_DEMO.md`) → `website/assets/demo.mp4` (keep < 7 MB; site limit 15 MB).
2. Fill `LINKS.md` and the `REPO_URL` link in `website/build.py`/`index.html`; push repo / deploy website yourself.
3. Paste `report/` into a copy of the course Overleaf template if it differs; choose the NeurIPS option
   (`preprint` now; `final` if the instructor wants it).
4. Review the slides visually (the agent could not render PDF pages: no poppler on the node).
5. Optional: RoentGen-v2 comparison only if you are MIMIC-credentialed (see BLOCKED).

## Status
- 2026-11-23 ~20:00: previous agent session died (login4 emergency reboot). Relaunched 2026-11-24.
- Stage 0 done. Stage 2.1 download DONE (job 20666721): all 12 images_*.tar.gz (~45 GB) in data/raw/, sizes verified.
- Stage 1 env job 20666719 FAILED (transformers import error, see NEXT TASK).
- src/, configs/, scripts/03_preprocess.sbatch were written but not reviewed/committed before the crash — review
  them, then commit.
- Metadata (Data_Entry_2017_v2020.csv, train_val_list.txt 86,524 lines, test_list.txt 25,596 lines, BBox_List_2017.csv,
  batch_download_zips.py) fetched from the official NIH Box folder on the login node (small files) → data/raw/.
- 2026-11-24 02:58: env rebuild 20673491 submitted (Miniconda at /scratch/user/hw987/miniconda3, pins
  transformers 4.46.3 / diffusers 0.31.0 / peft 0.13.2 / accelerate 1.1.1 / open_clip 2.29.0 / numpy<2.2).
  Preprocess 20673492 chained afterok (it needs pandas/sklearn from the env).
- src/ reviewed (split, preprocess, data, losses, models, train, metrics, gen_prompts) and committed. Added 16-bit
  PNG guard in preprocess; generation prompts now use the same label order as LoRA captions.
- 2026-11-24 03:15 (headless job 20673722): reviewed/finished lora_train.py (committed). Wrote eval.py, generate.py,
  filter_biomedclip.py and scripts 04_sizing, 05_train, 06_lora, 07_guidance, 08_generate (array), 09_filter, 10_eval.
- Sizing job 20673726 (RTX 6000, plan-mandated sizing GPU, ~15 min) chained afterok preprocess 20673492.
- 03:22: preprocess done (2:54). Sizing 20673749 on T4 running; runs 1–3 (20673750-52), LoRA 20673753, guidance 20673754 chained.
- 03:28: sizing OK on T4; runs 1–3 + LoRA running (all on t003, ETA ~04:35 / ~04:20).
- 04:02: run1 done (early stop ep 4, best ep 2, val macro AP 0.214); runs 2/3 at epoch 6 (val ≈ 0.240 / 0.246).
  LoRA OOMed at the step-1000 grid (training itself fine). Fixed + resubmitted as resume (20673821) → guidance 20673822.
  LaTeX hang diagnosed: kpathsea disk-walks texmf-dist for files missing from ls-R (hyperref's pd1enc.dfu etc.).
  Fix: `source scripts/texenv.sh` (TEXMF with '!!'). report/main.pdf now builds in < 1 min.
  (Leftover harmless stub files in report/ — *.dfu, hyperref.cfg, … — are gitignored; deletion needs approval.)
- 04:10: runs 2/3 COMPLETED. LoRA resume works (step-1000 grid in figures/lora_grid_step1000.png looks like NIH
  PA films: anatomy, corner markers, no collapse); ETA step 2000 ≈ 04:30. Eval re-submitted 20673833.
- 04:22: LoRA resume at ~step 1750 (ETA 04:27), guidance 20673822 chained. Drafted slides/slides.tex (Beamer,
  compiles, no overfull boxes; can't render pages here — no poppler) and slides/outline.md.
- 04:28: LoRA done → runs/med_aug/lora_sd15/step2000; grid figures/lora_grid_step2000.png looks realistic.
- 04:33: prompts built (data/synth/prompts.parquet): 4,950 = Hernia 450 + 3×1,500; 320 unique prompts. Grids rendering.
- 04:39: guidance = 7.0 (results/guidance.json). FINDING: class conditioning is weak — with equal seeds the
  per-class grids are nearly identical images (LoRA learned NIH style much more than finding text). Report this;
  BiomedCLIP filter pass rates will quantify class signal. Full chain submitted: gen array → filter → runs 4/5 → eval.
- 04:48: website/build.py + style.css written (index.html generated from results/, placeholders for pending items).
- 04:50: gen shards 0–5 at 168/619 (ETA ~05:13); shards 6–7 wait for T4s (ETA done ~05:47). Kept T4 (A100 would save
  ~30 min; plan allows upgrade only if > 2 h critical-path delay).
- 04:57: slides/make_pptx.py (editable PPTX + speaker_notes.md from results/) written; builds 11 slides.
- 05:05: README.md, LINKS.md, demo/RECORD_DEMO.md, scripts/make_submission.sh written. Gen shards at 328/619.
- 05:56: filter τ (real val positives, 85 % pass): Hernia −0.029 (only 21 val positives → noisy), Pneumonia −0.069,
  Fibrosis −0.073, Edema +0.017. FINDING: τ < 0 for 3/4 classes → real positives often score closer to "normal"
  than to their finding; BiomedCLIP zero-shot class signal is weak, so the filter is permissive. Report this.
- 06:03: **filter kept 162/4,950** (results/filter_stats.json): Hernia 401 pass fidelity → 46 after dedup;
  Pneumonia 297 → 54; Fibrosis 261 → 62; **Edema 0 pass fidelity**. Runs 4/5 (as specified) are training with these
  162 images — keep them, report honestly. Hypothesis: dedup cos > 0.95 is miscalibrated for CXRs (all CXRs are close
  in CLIP space). Diagnostic 20674231 compares real–real (different patients, TRAIN only) vs syn–syn NN similarity.
  If real different-patient pairs also exceed 0.95 often, add a tier-B variant with the dedup threshold calibrated on
  real train images (analogous to τ), clearly labelled as a post-hoc variant chosen without looking at test data.
- 06:10: diagnostic (results/filter_diag.json): NN cos among real TRAIN images of different patients: median 0.963,
  75 % > 0.95 → the 0.95 dedup threshold would discard most real images too (miscalibrated). Synthetic NN median
  0.981 (99.5 % > 0.95) → synthetic set genuinely less diverse. Syn→nearest real train q99 0.969 < real–real q95 0.982
  → no evidence of memorization. Submitted tier-B variant run4b_calib: dedup 0.982 (= real q95), same τ.
- 06:45: figures sample_grid + filter_hist built (synthetic scores sit far below real positives for P/F/E). Report
  Experiments results written with macros (report/tables.tex has per-run + per-comparison macros). run4b at epoch 5.
- 06:49: abstract + conclusion written (macros). Demo job running.
- 06:58: tier A complete (see Results). Tier-B submitted: run6_unfilt (random unfiltered, same per-class counts as
  run4b), run3_imb_s1 + run4b_calib_s1 (seed variance); eval of all 9 chained (20674469).
- 07:05: speaker notes expanded (555 words total; claims checked against results/). Ablations at ~6 min.
- 07:16: website gained filter-attrition explanation, run 4b sentence, takeaway section (7.8 MB incl. PDFs/PPTX).
  Ablation table code ready (fills when eval 20674469 lands). Ablations at epoch 2–3.
- 07:38: ablations done; seed replicates (7 T4 runs) + seed summary chained. See IMPORTANT in Results.
- 08:50: all seeds done; everything regenerated from final results.
- 08:20: report/slides/website reframed around seed-level analysis (committed). Waiting for run4_ours_s3 + job 20674580.
- Next: when 20674580 finishes → regenerate everything (make_figures, make_tables, make_pptx, website/build, latexmk ×2,
  copy PDFs/PPTX to website), check run4 seed numbers in text, then final consistency read + submission zip.
- (older) Next: ablation paragraph + table (report/slides/website), final
  consistency read of report/slides/website text, build submission zip (scripts/make_submission.sh) for human review.
- (older) after eval 20674250 → run4b paragraph, slides conclusion, PPTX, website, demo job.
- (old plan text follows): write
  results/guidance.json, submit 08_generate array (8×T4) then 09_filter afterok; figures/make_figures.py written.

## SU ledger
| date | balance | delta | note |
|---|---|---|---|
| 2026-11-23 | 19999.62 | ~0.4 | smoke (T4) + net check (CPU) |
| 2026-11-24 08:55 | 19203.53 | ~400 | myproject (used + pending, incl. agent-job hold) |
| 2026-11-24 03:15 | 19605.01 | ~395 | sbatch-reported balance; likely includes holds for pending/running jobs (agent job on `long`) — verify with myproject |

## Jobs
| id | name | GPU | why this GPU | elapsed | MaxRSS | state |
|---|---|---|---|---|---|---|
| 20666345 | medaug_smoke | T4 | trivial check | 00:00:01 | – | COMPLETED (no internet w/o proxy) |
| 20666348 | medaug_netcheck | none (short) | net only | <1 min | – | COMPLETED (all 200 with WebProxy) |
| 20666719 | medaug_env | none (short, 8c/16G) | pip/conda only | 00:20:06 | | FAILED (transformers 5.24 import error) |
| 20673491 | medaug_env | none (short, 8c/16G) | conda/pip only | 00:19:23 | 0.6 GB | COMPLETED (imports OK: torch 2.5.1+cu121, diffusers 0.31.0, transformers 4.46.3, peft 0.13.2, open_clip 2.29.0) |
| 20673492 | medaug_preprocess | none (medium, 16c/32G) | CPU decode/resize | 00:02:54 | 8.9 GB | COMPLETED (112,120 imgs, 0 missing; norm mean 0.505 std 0.251 on train) |
| 20673726 | medaug_sizing | RTX 6000 | plan-mandated sizing test | – | – | CANCELLED (RTX queue est. start 11-27) |
| 20673749 | medaug_sizing | T4 | RTX unavailable; T4 node idle — measure T4 directly | 00:04:00 | 8.7 GB | COMPLETED |
| 20673750-52 | medaug_run1_raw/run2_aug/run3_imb | T4 | sizing: 5.5 GB, 150 img/s → ~7.7 min/epoch, ≤ ~70 min | 0:2x / 0:36 / 0:37 | 8.7 GB | COMPLETED (~290 img/s, 4 min/epoch) |
| 20673753 | medaug_lora | T4 | sizing: 2.9 GB, 0.89 step/s → 2000 steps 37 min + ~8 min VAE cache | ~00:27 | | FAILED at step 1000: OOM in checkpoint-grid VAE decode (16×512² in one batch); step1000 weights + latent cache saved |
| 20673821 | medaug_lora (resume) | T4 | training fit in 2.9 GB; grid fixed (per-class + VAE slicing) | 00:24:41 | 2.5 GB | COMPLETED (resume OK; steps 1001–2000 in 19.3 min) |
| 20673770 | medaug_eval (runs 1–3) | none (short, 16c) | bootstrap numpy | 00:00:56 | 0.1 GB | FAILED (run list arrived split → only run1; arg-passing bug) |
| 20673833 | medaug_eval (runs 1–3) | none (short, 16c) | bootstrap numpy | 00:00:23 | | COMPLETED |
| 20673754 | medaug_guidance | T4 | prompts + guidance grids | – | – | CANCELLED (LoRA 20673753 failed) |
| 20673822 | medaug_guidance | T4 | prompts + guidance grids | 00:09:07 | 1.4 GB | COMPLETED |
| 20673956_[0-7] | medaug_gen | T4 ×8 (array) | SD1.5 fp16 inference ≪ 16 GB; 8 tasks for wall time | 00:33–00:37 each | 1.5 GB | COMPLETED 05:48 (4,950 images, 3.1 s/img) |
| 20673957 | medaug_filter | T4 | BiomedCLIP ViT-B/16 inference | 00:04:39 | 2.2 GB | FAILED (np.load object-array prompts; fixed) |
| 20674209 | medaug_filter | T4 | same | 00:00:45 | 1.8 GB | COMPLETED — kept only 162/4,950 |
| 20674231 | medaug_filterdiag | T4 | NN-similarity diagnostic (train only) | 00:03:08 | | COMPLETED (results/filter_diag.json) |
| 20674248 | medaug_filter_calib | T4 | filter w/ dedup 0.982 | 00:02:44 | | COMPLETED — kept 916 (H 370, P 288, F 258, E 0) |
| 20674249 | medaug_run4b_calib | T4 | as run 4 | 00:38:15 | | COMPLETED |
| 20674458 | medaug_demo | T4 | demo/demo.py end-to-end check | 00:03:46 | | COMPLETED (95 s after model load; demo/demo_output.png) |
| 20674250 | medaug_eval (6 runs) | none (short, 16c) | bootstrap | 00:00:47 | | COMPLETED |
| 20674466-68 | run6_unfilt / run3_imb_s1 / run4b_calib_s1 | T4 | tier-B ablations (unfiltered; seed 1) | ~00:37 each | | COMPLETED |
| 20674469 | medaug_eval (9 runs) | none (short, 16c) | bootstrap | 00:01:53 | | COMPLETED |
| 20674572-79 | run3_imb_s2/s3, run4b_calib_s2/s3, run4_ours_s1/s2/s3 | T4 | seed replicates (training variance) | ~00:37 each | | COMPLETED |
| 20674580 | medaug_seeds | none (short, 16c) | eval + seed_summary.py | 00:02:28 | | COMPLETED |
| 20673958 / 20673959 | medaug_run4_ours / run5_bce_syn | T4 | same as runs 1–3 | – | – | CANCELLED (dependency failed) |
| 20674210 / 20674211 | medaug_run4_ours / run5_bce_syn | T4 | same as runs 1–3 (5.5 GB) | 00:36 / 00:37 | | COMPLETED (162 synthetic; best val 0.244 ep5 / 0.235 ep7) |
| 20673976 | medaug_gifs | T4 | demo/make_gifs.py, 4×25 decoded frames | 00:02:06 | | COMPLETED (GIFs downscaled to 192 px, 4.4 MB total) |
| 20673965 | medaug_eval (runs 1–5) | none | – | – | – | CANCELLED (dependency failed) |
| 20674212 | medaug_eval (runs 1–5) | none (short, 16c) | bootstrap numpy | 00:01:37 | | COMPLETED |
| 20666721 | medaug_download | none (medium, 8c/8G) | network bound, 6 parallel curls | 00:01:52 | | COMPLETED (12/12 tars, sizes OK) |

## Decisions/deviations from plan.md
- Filter: plan's dedup cos 0.95 kept 162/4,950 (run 4 = as specified, headline). Post-hoc tier-B variant run4b_calib
  uses dedup 0.982 = 95th pct of real-train different-patient NN similarity (train data only, chosen before any
  run-4 test result was seen). Report both; label run4b as post-hoc.
- LoRA: steps 1–1000 trained in job 20673753; steps 1001–2000 in 20673821 resumed from the saved step-1000 LoRA
  weights with a fresh AdamW state (the first job crashed in the grid step, not in training). Report this.
- Data source: official NIH Box folder (https://nihcc.app.box.com/v/ChestXray-NIHCC). Tars downloaded via Box
  shared-file endpoint using file IDs from the public folder listing (images folder 37178474737); each file's byte
  size is checked against the size Box lists. (The static links in batch_download_zips.py are kept in data/raw/ as backup.)

- Sizing test run on **T4 instead of RTX 6000** (2026-11-24 03:22): all RTX nodes busy, squeue estimated start
  2026-11-27; T4 node t003 was idle. Measuring T4 directly replaces the RTX×2 projection. Runs 1–3 + LoRA chained
  afterok sizing on T4 to save queue time; will scancel if sizing shows OOM or projected time > limits.

- **GPU decision (sizing 20673749, T4 measured; results/sizing_*_t4.json):** classifier peak 5.5 GB, 150 img/s,
  loader wait 0.6 %, 7.7 min/epoch → ≤ 8 epochs ≈ 1 h. LoRA (bs 4, grad ckpt) peak 2.9 GB, 0.89 step/s → 2000
  steps ≈ 37 min; VAE encode 12 img/s → 5,554-image cache ≈ 8 min. Both well under 13 GB / 3 h → **T4 for both**.

## Results so far
- **FINAL (08:50), 4 seeds each:** run4−run3 tail-4 per seed −0.000/+0.013/+0.005/−0.003 → mean +0.004
  [−0.007, +0.014]; run4b−run3 mean +0.004 [−0.015, +0.024]. Tail-4 mean±SD: run3 0.189±0.009, run4 0.192±0.003,
  run4b 0.193±0.007. Conclusion: no reliable benefit. All outputs rebuilt (report 6 pp, Beamer 13 pp, PPTX 12, website 7.9 MB).
- **Seed-level result (08:20, results/seed_summary.json, partial for run4):** run4b−run3 tail-4 per seed +0.005, +0.020,
  +0.002, −0.010 → mean +0.004, t-interval over 4 seeds [−0.015, +0.024] → **no reliable benefit**. Baseline run3
  tail-4 across seeds 0.196/0.176/0.188/0.195 (range 0.019). Report, Beamer (13 pp, new "One seed is not enough"
  slide), PPTX (12 slides), website all rewritten around this; numbers via macros/results.
- **IMPORTANT (07:36) — seed variance is as large as the effect.** run3 seed1 − run3 seed0 tail-4 −0.019
  [−0.037, −0.002] (same config!). run4b−run3: seed0 +0.005 [−0.013, +0.020] n.s.; seed1 +0.020 [+0.003, +0.036] sig.
  → test-bootstrap CIs miss training variance; the tier-A "no significant difference" must be reframed as
  "inconclusive: any effect ≤ ~0.02 tail-4 AP, same size as seed noise". Filter ablation: run4b (filtered) − run6
  (unfiltered, equal counts) tail-4 +0.010 [−0.006, +0.025], macro +0.006 [+0.001, +0.011].
  Running seeds 2–3 for run3/run4b and 1–3 for run4 → results/seed_summary.json (t-interval across 4 seeds).
  After that: rewrite abstract/results/conclusion/slides/website around the seed-level analysis.
- **TIER A DONE (06:58).** run4b_calib (post-hoc, 916 syn): macro 0.291, tail-4 0.201; run4b−run3 tail-4 +0.005
  [−0.013, +0.020] → n.s. Headline: synthetic augmentation gives no significant tail gain over weighted BCE.
  report/main.pdf (5 pp), slides/slides.pdf (12 pp), slides/slides.pptx (11), website/index.html (4.6 MB) all rebuilt
  from results/ via macros. SU: myproject 603 used+pending (incl. agent-job hold).
- **Runs 4/5 (06:40, results/compare_*.json, paired patient bootstrap 1000×):**
  run4 (wBCE+aug+162 syn) macro 0.288 [0.276, 0.303], tail-4 0.195 [0.160, 0.238], ECE 0.105;
  run5 (BCE+aug+162 syn) macro 0.280, tail-4 0.168 [0.123, 0.218].
  run4−run3 tail-4 −0.000 [−0.017, +0.020] → **no significant difference**; macro +0.001 [−0.004, +0.007].
  run5−run2 tail-4 −0.007 [−0.021, +0.007] → n.s. run4−run2 tail-4 +0.020 [+0.003, +0.041] (sig.; driven by weighting).
- **Runs 1–3 on test (results/run*.json, summary.csv; 95 % patient-bootstrap CI, 1000×):**
  | run | macro PR-AUC | tail-4 PR-AUC | AUROC | macro ECE |
  |---|---|---|---|---|
  | 1 BCE raw | 0.251 [0.243, 0.262] | 0.096 [0.081, 0.124] | 0.795 | 0.014 |
  | 2 BCE+aug | 0.284 [0.270, 0.300] | 0.175 [0.135, 0.219] | 0.811 | 0.017 |
  | 3 wBCE+aug | 0.287 [0.274, 0.302] | 0.196 [0.158, 0.237] | 0.807 | 0.102 |
  Run3−run2: tail-4 +0.021 CI [−0.002, +0.044] → not significant; weighting raises ECE a lot (0.017→0.102).
  Hernia AP drives tail-4 (0.07/0.36/0.46); Pneumonia AP ≈ 0.05 in all runs (near prevalence).
- Split (results/split_stats.json): train 69,219 / val 17,305 / test 25,596 images; patients 22,407 / 5,601 / 2,797;
  zero patient overlap. Train-count tail-4 = Hernia 120, Pneumonia 728, Fibrosis 995, Edema 1,075 (matches plan).
  LoRA subset 5,554 (2,777 tail-positive + 2,777 other). Env note: pip resolved pandas 3.1.1 / numpy 2.1.3.

## Ablations 2–3 (added 2026-11-24)
Run by the headless agent (job 20682246); details, jobs and decisions in `ablations/PROGRESS_ABL.md`.
- **Ablation 2, amount** (run7_syn25 / run7_syn50, seeds 0–3; 25 / 50 % of the run4b filtered pool per class, since
  +1×/+3× real tail count was unreachable): tail-4 Δ vs run3 +0.004 [−0.014, +0.022] / +0.001 [−0.020, +0.023]
  (100 % = run4b: +0.004 [−0.015, +0.024]) → no reliable effect, no trend (results/seed_summary.json).
- **Ablation 3, base SD v1.5 vs LoRA** (same 4,950 prompts/seeds, guidance 7.0, same filter): base images are
  illustrations, not radiographs (figures/base_vs_lora_grid.png), yet the filter kept 3,291 vs 916 (LoRA)
  (results/filter_stats_base_calib.json) → the zero-shot filter does not reject non-radiographs. run8_base at the
  LoRA counts (seeds 0–3, RTX 6000 because of the T4 queue): base − LoRA(run4b) tail-4 +0.002 [−0.013, +0.016],
  base − run3 +0.006 [−0.010, +0.022] → no reliable difference. Headline claim unchanged.
- Report (tab:amountgen, fig:basevslora, 2 paragraphs, abstract/conclusion/limitations; main text still ends on p. 6),
  Beamer ("Tail classes" frame → "Ablations" frame, tail figs in backup), PPTX slide 9, speaker notes, outline and
  website updated; PDFs/PPTX copied to website; submission zip rebuilt (16.5 MB, 221 files).
- SU: myproject used&pending 846 after all ablation jobs.
- Human: please look at slide 9 of slides.pptx / frame "Ablations" in slides.pdf (agent cannot render pages).
