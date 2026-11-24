# plan_ablations.md — Tier-B ablations 2 and 3 (ratio sweep, base SD vs LoRA)

You are a coding agent resuming the finished med_aug project to add two ablations from `plan.md` §3 Stage 6
that were never run. Read, in order: `~/.claude/CLAUDE.md`, `plan.md` (§0 hard rules still apply), `PROGRESS.md`
(project state; the "Decisions/deviations" and "Results so far" sections matter), then this file.
Track this work in `ablations/PROGRESS_ABL.md` (create it; same format as plan.md §7).
**Do not write "## ALL DONE" anywhere** — the wrapper exits when `ablations/PROGRESS_ABL.md` contains a line
`## ABLATIONS DONE`.

## Context (verified 2026-11-24)
- Everything in plan.md tier A + ablations 1 and 4 is done. Baseline = `run3_imb`; headline synthetic run =
  `run4b_calib` (916 filtered synthetic images, `synth/filtered_calib.npz`, dedup 0.982). Seeds 0–3 exist for
  run3_imb, run4_ours, run4b_calib (`_s1.._s3` suffixes). Seed noise on tail-4 PR-AUC ≈ 0.02, so **single-seed
  comparisons are not interpretable — every new configuration gets seeds 0–3** and is summarised with the
  seed-level paired analysis in `src/medaug/seed_summary.py`.
- Filtered pool per class (results/filter_stats_calib.json): Hernia 370, Pneumonia 288, Fibrosis 258, Edema 0.
  Real train positives: Hernia 120, Pneumonia 728, Fibrosis 995, Edema 1,075.
- Existing code already supports what's needed:
  - `generate.py`: omit `--lora` → base SD v1.5; `--tag base` writes `synth/base_XX.npz`. Prompts and per-image
    seeds are the same as the LoRA run, so the comparison is paired. Guidance comes from results/guidance.json
    (chosen for LoRA) — use it unchanged for base too and state that in the report.
    `scripts/08_generate.sbatch` takes `LORA` and `TAG` env vars; pass `LORA=` (empty) for base — check that an
    empty value really reaches `generate.py` as "no LoRA" (`${LORA:-default}` substitutes the default for an empty
    string! use a small edit, e.g. `LORA=none` mapped to no `--lora`, and commit it).
  - `filter_biomedclip.py --tag base --dedup 0.982 --out filtered_base_calib` → `synth/filtered_base_calib.npz`,
    `results/filter_stats_base_calib.json`. τ comes from real val positives, so it is identical to the LoRA run.
    `scripts/09_filter.sbatch` takes `TAG` and `FILTER_ARGS` ("+"-separated).
  - config key `synthetic_max_per_class: {Hernia: n, ...}` subsamples the synthetic file (seeded); see
    `configs/run6_unfilt.yaml`.
  - `scripts/05_train.sbatch <config>` (T4), `scripts/10_eval.sbatch` (RUNS/COMPARE env, "+"-separated),
    `scripts/13_seed_summary.sbatch`.

## Ablation 2 — amount of synthetic data (ratio sweep)
The plan's "+1× / +3× real tail count" is not reachable: the filter kept 288/258/0 images for
Pneumonia/Fibrosis/Edema vs 728/995/1,075 real. Re-define it as a sweep over the fraction of the filtered pool,
per class proportionally, and say so in the report (deviation):

| Config | synthetic | synthetic_max_per_class |
|---|---|---|
| run7_syn25 | filtered_calib.npz | Hernia 92, Pneumonia 72, Fibrosis 64 |
| run7_syn50 | filtered_calib.npz | Hernia 185, Pneumonia 144, Fibrosis 129 |
| (100 %) = run4b_calib | existing | – |
| (0 %) = run3_imb | existing | – |

All other keys identical to `configs/run4b_calib.yaml`. Seeds 0–3 → 8 classifier runs.
Hernia alone gives +0.77× / +1.5× / +3.1× of its real count across 25/50/100 %; mention that.

## Ablation 3 — base SD v1.5 vs LoRA-adapted generator
1. Generation array with base SD: `sbatch --array=0-7 --export=ALL,LORA=none,TAG=base scripts/08_generate.sbatch`
   (after the LORA=none fix). Same 4,950 prompts. T4, ~35 min/task.
2. Filter (afterok): `TAG=base FILTER_ARGS=--dedup+0.982+--out+filtered_base_calib` on T4, ~10 min.
3. Record filter attrition for base vs LoRA (generated / pass fidelity / kept per class) — this is a result in
   itself even before any classifier run.
4. Classifier, equal counts: let k_c = min(base kept_c, LoRA kept_c) per class.
   - `run8_base`: synthetic `filtered_base_calib.npz`, `synthetic_max_per_class` = k_c.
   - If any k_c < LoRA kept_c, also add `run8_lora_matched`: `filtered_calib.npz` capped at the same k_c, so the
     comparison is at equal counts. Otherwise compare run8_base directly with run4b_calib.
   - If base keeps 0 images in every class, skip the classifier runs; report the attrition table only.
   Seeds 0–3 for each new config.
5. Also save a base-vs-LoRA sample grid (same prompts/seeds, 2 per tail class) to
   `figures/base_vs_lora_grid.png` (small; CPU or reuse the filter job).

## Jobs and GPU
- All GPU jobs on **T4** (`gpu:t4:1`): sizing showed classifier 5.5 GB peak / ~1 h worst case, generation fits
  (it ran on T4 before). State this when submitting (plan.md §0.3).
- Submit order (keep the queue busy): generation array first (critical path), then the 8 ratio-sweep runs at once,
  then filter → run8* chained `afterok`. Eval with `10_eval.sbatch` per batch; compare each new run against the
  same-seed run3_imb (e.g. `run7_syn25_s1:run3_imb_s1`) and run8_base vs run4b_calib (or run8_lora_matched) per seed.
- Extend `seed_summary.py` (CONFIGS list; add a base-vs-LoRA paired comparison) and rerun it.
- Estimated compute: 8 gen tasks × ~0.6 h + 1 filter + 12–16 classifier runs × ~0.65 h ≈ 13–16 T4 GPU-hours.
- **Budget guard:** run `myproject` before submitting and after each stage; log in PROGRESS_ABL.md. Stop and
  write under `## BLOCKED` if cumulative project usage passes 2,000 SU (≈ 800 used as of 2026-11-24 08:55).
- A job failing twice for the same reason → stop and write it under `## BLOCKED`.

## Write-up (after results)
- Results to `results/*.json` via eval/seed_summary only; never type numbers by hand.
- Report (`report/`): add a short "Amount of synthetic data" and "Generator adaptation" paragraph + one table
  (seed mean ± SD and the seed-level t-interval of the paired difference), via `report/make_tables.py` macros.
  Keep ≤ 6 pages excluding references; tighten other text if needed. Remove "base-model choice" from limitations
  only if the base-vs-LoRA run actually answers it; keep "general-domain generator" otherwise.
- Slides: update the ablations slide in `slides/slides.tex`, `slides/make_pptx.py`, `slides/outline.md`,
  `slides/speaker_notes.md`; keep the deck within 8 minutes (replace, don't just add).
- Website: add the two ablations to the results section (and the base-vs-LoRA grid).
- Interpretation rule: a difference is "a gain" only if the seed-level interval excludes 0. Say so plainly
  otherwise. Don't change the headline claim unless the data force it.
- Rebuild PDFs, PPTX, website, then `bash scripts/make_submission.sh`.
- Commit on `dev` after each completed step. Never push.

## FINAL DELIVERABLES CHECKLIST (set by human 2026-11-24 — mandatory before "## ABLATIONS DONE")
Course requirements: `instructor_reqs.md` (8-min talk, ≤ 6-page NeurIPS report, website, ZIP). Every item below
must reflect the new ablation results, with numbers from `results/` only. Tick each one in PROGRESS_ABL.md with
the command you ran to verify it.
1. `results/summary.csv`, `results/seed_summary.json`, all new `results/compare_*.json` — regenerated.
2. Figures (`figures/make_figures.py`): any figure that lists runs (e.g. tail_ap) includes the new runs where it
   helps; new `base_vs_lora_grid.png`/`.pdf`; optionally a small ratio-sweep plot (tail-4 mean ± SD vs % synthetic).
3. Report: `report/make_tables.py` macros + tables, Experiments section, abstract/conclusion/limitations if the
   findings change them. Recompile `report/main.pdf`; check page count ≤ 6 excl. references
   (`pdfinfo` or the log) and no `??` / undefined refs in the log.
4. Slides: `slides/slides.tex` → `slides/slides.pdf`; `slides/make_pptx.py` → `slides/slides.pptx`;
   `slides/outline.md`; `slides/speaker_notes.md` (total still ≈ 8 min — count words, ~130 wpm).
   Beamer and PPTX must have the same slide content.
5. Website: `website/build.py` → `website/index.html` (ablation results + base-vs-LoRA grid in the demo/results
   section), copy the new `report.pdf`, `slides.pdf`, `slides.pptx` into `website/`, new images into
   `website/assets/`. Total size < 15 MB.
6. `README.md`: reproduction steps for ablations 2–3 (sbatch commands in order) and updated one-line result.
7. Demo (`demo/`): unchanged unless it references numbers that changed — check.
8. `LINKS.md`: leave the human placeholders, but make sure nothing else is stale.
9. `bash scripts/make_submission.sh` → `/scratch/user/hw987/med_aug_submission.zip`; list its contents and confirm
   the new figures/results are inside and no data/checkpoints/npz are.
10. Consistency sweep: grep report, slides, PPTX text (via python-pptx), speaker notes, website and README for the
   old headline numbers and for "not run" / "ratio" / "base" wording; every claim must match the final results.
11. Update "Human TODO" in `PROGRESS.md` (demo video, links, Overleaf paste, visual slide check still open).

- Finally append a short summary to `PROGRESS.md` (new section `## Ablations 2–3 (added 2026-11-24)`) and write
  `## ABLATIONS DONE` at the top of `ablations/PROGRESS_ABL.md`.
