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
- Next: when 20683372 finishes → write-up (report, slides, website), rebuild, make_submission.
- (old) Next: when filter 20682266 finishes → attrition table, k_c, write run8 configs, submit run8_base (+ run8_lora_matched
  if needed) seeds 0–3, eval chain, base-vs-LoRA grid. Meanwhile prepare write-up code.

## SU ledger
| date | myproject used&pending | note |
|---|---|---|
| 2026-11-24 16:16 | 541.39 | before first submission (includes agent-job hold) |
| 2026-11-24 17:07 | 971.00 | after gen + filter + 8 run7; run8 + evals pending (under 2,000 guard) |

## Jobs
| id | name | GPU | why this GPU | elapsed | MaxRSS | state |
|---|---|---|---|---|---|---|
| 20682264_[0-7] | medaug_gen (LORA=none, TAG=base) | T4 ×8 | SD1.5 fp16 inference ~1.5 GB; ran on T4 before (~35 min/task) | 00:36–00:39 | | COMPLETED |
| 20682266 | medaug_filter (base, dedup 0.982) | T4 | BiomedCLIP inference ~2 GB, ~10 min | 00:04:45 | | COMPLETED (kept 3,291) |
| 20682278–88 | run7_syn25/syn50 seeds 0–3 | T4 ×8 | classifier peak 5.5 GB, ~40 min | 00:35–00:40 | | COMPLETED |
| 20682289 | medaug_eval (run7 vs same-seed run3) | none (short) | bootstrap numpy | 00:01:17 | | FAILED (run3_imb not in RUNS) |
| 20683371 | medaug_eval (run7 + run3 seeds) | none (short) | bootstrap numpy | | | submitted |
| 20683364/66/67/69 | run8_base s1/s2/s3/s0 | T4 ×4 | classifier peak 5.5 GB, ~40 min | | | submitted |
| 20683372 | medaug_seeds (eval run8 vs run3/run4b + seed_summary) | none (short) | bootstrap numpy | | | afterok run8 + 20683371 |

## Decisions/deviations from plan.md
- Ablation 2 defined as 25/50/100 % of the filtered pool per class (plan's +1×/+3× real tail count unreachable:
  filter kept 288/258/0 vs 728/995/1,075 real). The synthetic subsample is drawn with the training seed, so each
  seed sees a different subset (subset variance is part of the seed-level interval).
- Ablation 3 uses guidance 7.0 from results/guidance.json (chosen for the LoRA) unchanged for base SD.

## Results so far
- **Filter attrition, base SD vs LoRA** (results/filter_stats_base_calib.json vs filter_stats_calib.json; same τ,
  dedup 0.982): generated 450/1,500/1,500/1,500 (H/P/F/E) for both. Pass fidelity base 433/1,270/1,485/103 vs
  LoRA 401/297/261/0; kept base 433/1,270/1,485/103 (3,291) vs LoRA 370/288/258/0 (916). Base images are
  illustration-like (figures/base_vs_lora_grid.png), yet pass the BiomedCLIP filter far more often and are never
  removed by dedup → the fidelity filter does not detect out-of-domain images; it measures finding-vs-"normal CXR"
  text similarity, which non-radiographs can win. Important for the report.
- Ratio sweep per-seed test numbers in results/run7_*.json (eval 20682289 log); seed-level summary pending.
