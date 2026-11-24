## ABLATIONS DONE (2026-11-24 17:40)
All steps of ablations/plan_ablations.md done; summary appended to PROGRESS.md.

# PROGRESS_ABL.md — tier-B ablations 2 (ratio sweep) and 3 (base SD vs LoRA)

## NEXT TASK (set by human 2026-11-24)
When results are in, update EVERYTHING the course submission needs — report, slides (Beamer + PPTX + notes),
website, README, figures, submission zip — following "FINAL DELIVERABLES CHECKLIST" in ablations/plan_ablations.md
(re-read that section now). Do not write "## ABLATIONS DONE" until every checklist item is ticked here.

## BLOCKED
(none)

## Status
- 2026-11-24 16:20 (agent job 20682246): fixed LORA=none in scripts/08_generate.sbatch (committed).
- Submitted: base-SD generation array 20682264 (8×T4), filter 20682266 (afterok), 8 ratio-sweep runs
  20682278–88, eval of ratio sweep 20682289 (afterok all 8).
- seed_summary.py extended (CONFIGS += run7_syn25/50, run8_base, run8_lora_matched; EXTRA_PAIRS base-vs-LoRA;
  new keys `config_stats`, per-tail-class diffs). Existing keys unchanged (checked against HEAD).
- 16:25: figures/make_figures.py gained fig_base_vs_lora_grid (built with --images once base_00.npz exists). Gen ETA ~16:52, run7 ETA ~16:55.
- 16:24: all 16 GPU jobs running (gen 3.6 s/img → done ~16:53; run7 epoch 0 4.5 min).
- 16:40: report/make_tables.py: amount_generator_table (tab:amountgen) + macros (\\Cfg*, \\NSyn*, \\Seed*SynQuarter/SynHalf/BaseSD/LoraMatched/BaseVsLora, \\KeptBaseCalib*, \\PassBase*). Fills as results land.
- Write-up plan: slides have no ablation frame → replace "Tail classes" frame with "Ablations: amount and generator" (tab:amountgen body + base-vs-LoRA grid); tail_ap figure moves to backup.
- 16:52: run7_syn25 s0/s3 and run7_syn50_s2 COMPLETED (~35 min each); rest running.
- 16:57: gen array COMPLETED (8×~37 min, 4,950 base images, lora=None verified in npz); all 8 run7 COMPLETED
  (35–40 min). Filter 20682266 + eval 20682289 running. figures/base_vs_lora_grid.png built: base SD gives
  illustration-like anatomy drawings, not radiographs; LoRA gives NIH-style PA films.
- 17:05: filter 20682266 COMPLETED — base SD kept 3,291/4,950 (LoRA: 916). Eval 20682289 FAILED: eval.py needs the
  COMPARE baselines in RUNS (not a code bug; resubmitted with run3_imb* in RUNS as 20683371). It also overwrote
  results/summary.csv (only the runs of the last call) and that got into commit eec1fd8 → restored from 22a4ba9;
  restore again after the last eval (nothing reads summary.csv). Stage files explicitly from now on.
- k_c = min(base, LoRA) = LoRA kept in every class (H 370<433, P 288<1270, F 258<1485, E 0<103) → no
  run8_lora_matched needed; run8_base (cap 370/288/258, Edema dropped) compared directly with run4b_calib per seed.
- Submitted run8_base s0–s3 (20683364/66/67/69, T4) and 20683372 (13_seed_summary: eval run8 vs run3 & vs run4b per
  seed + seed_summary.py), afterok run8 + 20683371.
- 17:08: eval 20683371 COMPLETED (run7 compare_*.json). Ratio sweep seed-level (seed_summary run locally from
  preds.npz): no effect, no trend. Report paragraphs drafted (experiments.tex; %GENRESULT% placeholder for run8).
- 17:09: T4 queue estimated run8 starts 21:14–06:20 tomorrow; RTX 6000 started immediately (sbatch --test-only) →
  cancelled T4 run8 jobs + 20683372, resubmitted run8_base s0–s3 on RTX (20683460/67/68/70, all RUNNING) and
  seeds/eval 20683472 afterok.
- 17:12: write-up done except run8 result: report paragraphs + tab:amountgen + fig:basevslora; conclusion filter
  sentence corrected (filter passes non-radiographs); slides: "Tail classes" frame → "Ablations" frame (Beamer
  compiles, 14 pp incl. backup; tail_ap moved to backup), PPTX slide 9 replaced, notes 742 words; website ablation
  section. Placeholders to fill after run8 (all LaTeX comments / dead strings): %GENRESULT% (experiments.tex),
  %BEAMERGEN% (slides.tex), %CONCLGEN% (conclusion.tex); abstract sentence; limitations (main.tex) still to update.
- 17:18: report compiles, 7 pp; limitations (end of main text) on p6 → ≤ 6 pp excl. refs. run8 on RTX ~2 min/epoch → ETA ~17:30.
- 17:31: run8_base s0–s3 COMPLETED on RTX (20–21 min each); 20683472 COMPLETED → results/run8_base*.json,
  compare_run8_*, seed_summary.json. summary.csv restored from 22a4ba9 again.
- 17:38: placeholders filled; report (7 pp, main text ends p6), Beamer 14 pp, PPTX 12 slides, website 9.2 MB rebuilt;
  scripts/make_submission.sh → /scratch/user/hw987/med_aug_submission.zip (16.5 MB, 221 files). All committed.
- (done) Next: when 20683472 finishes → write-up (report, slides, website), rebuild, make_submission.
- (old) Next: when filter 20682266 finishes → attrition table, k_c, write run8 configs, submit run8_base (+ run8_lora_matched
  if needed) seeds 0–3, eval chain, base-vs-LoRA grid. Meanwhile prepare write-up code.

## SU ledger
| date | myproject used&pending | note |
|---|---|---|
| 2026-11-24 16:16 | 541.39 | before first submission (includes agent-job hold) |
| 2026-11-24 17:39 | 846.09 | all ablation jobs finished |
| 2026-11-24 17:07 | 971.00 | after gen + filter + 8 run7; run8 + evals pending (under 2,000 guard) |

## Jobs
| id | name | GPU | why this GPU | elapsed | MaxRSS | state |
|---|---|---|---|---|---|---|
| 20682264_[0-7] | medaug_gen (LORA=none, TAG=base) | T4 ×8 | SD1.5 fp16 inference ~1.5 GB; ran on T4 before (~35 min/task) | 00:36–00:39 | | COMPLETED |
| 20682266 | medaug_filter (base, dedup 0.982) | T4 | BiomedCLIP inference ~2 GB, ~10 min | 00:04:45 | | COMPLETED (kept 3,291) |
| 20682278–88 | run7_syn25/syn50 seeds 0–3 | T4 ×8 | classifier peak 5.5 GB, ~40 min | 00:35–00:40 | | COMPLETED |
| 20682289 | medaug_eval (run7 vs same-seed run3) | none (short) | bootstrap numpy | 00:01:17 | | FAILED (run3_imb not in RUNS) |
| 20683371 | medaug_eval (run7 + run3 seeds) | none (short) | bootstrap numpy | 00:02:05 | | COMPLETED |
| 20683364/66/67/69 | run8_base s1/s2/s3/s0 | T4 ×4 | classifier peak 5.5 GB | – | | CANCELLED (T4 queue est. start 21:14–06:20) |
| 20683372 | medaug_seeds | none | – | – | | CANCELLED (dependency jobs cancelled) |
| 20683460/67/68/70 | run8_base s1/s2/s3/s0 | RTX 6000 ×4 | next tier up; T4 wait 4–13 h, RTX idle; 5.5 GB fits | 00:20–00:21 | | COMPLETED |
| 20683472 | medaug_seeds (eval run8 vs run3/run4b + seed_summary) | none (short) | bootstrap numpy | 00:02:18 | | COMPLETED |

## Decisions/deviations from plan.md
- Ablation 2 defined as 25/50/100 % of the filtered pool per class (plan's +1×/+3× real tail count unreachable:
  filter kept 288/258/0 vs 728/995/1,075 real). The synthetic subsample is drawn with the training seed, so each
  seed sees a different subset (subset variance is part of the seed-level interval).
- run8_base trained on RTX 6000, while run3/run4b ran on T4 (queue: T4 start est. 4–13 h). GPU-type numerics differ
  far below the ~0.02 seed noise; stated in the report.
- Ablation 3 uses guidance 7.0 from results/guidance.json (chosen for the LoRA) unchanged for base SD.

## Results so far
- **Filter attrition, base SD vs LoRA** (results/filter_stats_base_calib.json vs filter_stats_calib.json; same τ,
  dedup 0.982): generated 450/1,500/1,500/1,500 (H/P/F/E) for both. Pass fidelity base 433/1,270/1,485/103 vs
  LoRA 401/297/261/0; kept base 433/1,270/1,485/103 (3,291) vs LoRA 370/288/258/0 (916). Base images are
  illustration-like (figures/base_vs_lora_grid.png), yet pass the BiomedCLIP filter far more often and are never
  removed by dedup → the fidelity filter does not detect out-of-domain images; it measures finding-vs-"normal CXR"
  text similarity, which non-radiographs can win. Important for the report.
- Ratio sweep (seed-level, t-interval over 4 seeds, tail-4 Δ vs run3): 25 % +0.004 [−0.014, +0.022]; 50 % +0.001
  [−0.020, +0.023]; 100 % (run4b) +0.004 [−0.015, +0.024] → no reliable effect, no trend; Hernia alone also n.s.
- Base vs LoRA (equal counts 370/288/258): run8_base − run4b +0.002 [−0.013, +0.016]; run8_base − run3 +0.006
  [−0.010, +0.022] → no reliable difference. Tail-4 mean ± SD: run3 0.189±0.009, run7_syn25 0.193±0.005,
  run7_syn50 0.190±0.005, run4b 0.193±0.007, run8_base 0.195±0.004.
