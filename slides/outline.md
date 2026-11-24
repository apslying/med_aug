# Slide outline (source for slides.tex and make_pptx.py) — 8 min, ~10 content slides

Numbers marked {key} are filled from results/*.json by the slide builders; never type them by hand.

1. **Title** — Controlled Generative Augmentation for Long-Tailed Multi-Label CXR Classification. Hengyi Wu, TAMU.
2. **Problem: the long tail** — figure class_freq. Hernia has 120 positive training images, Infiltration 11,084.
   Tail-4 = Hernia, Pneumonia, Fibrosis, Edema. Baseline tail-4 PR-AUC {run3_imb.tail4_ap} vs macro {run3_imb.macro_ap}.
3. **Research question** — Do filtered synthetic tail-class images improve tail detection *beyond a reweighted
   loss*, measured on the untouched official test set with patient-level CIs?
4. **Related work & positioning** — CheXNet (backbone); focal / class-balanced / ASL (loss-level reweighting:
   no new visual variation); latent diffusion, RoentGen (CXR generation; v2 gated on MIMIC credentialing);
   BiomedCLIP (filter). Our niche: generator + calibrated filter + strong imbalance baseline + honest CIs.
5. **Pipeline** — split (patient-disjoint) → LoRA on SD v1.5 (train only) → co-occurrence prompts →
   DPM-Solver++ generation → BiomedCLIP fidelity (τ from real val positives) + dedup → DenseNet-121.
6. **No leakage** — official test list untouched; StratifiedGroupKFold by patient; 0 patient overlap;
   prompts, LoRA data, normalization from train only; thresholds from val only.
7. **Baseline ladder** — runs 1–3 table (BCE → +aug → weighted BCE).
8. **Main results** — table: macro PR-AUC, tail-4 PR-AUC (CIs), AUROC, sens@95spec, F1, ECE for runs 1–5.
9. **Ablations: amount and generator** — table (tab:amountgen body): 0/25/50/100 % of the filtered pool and base SD
   v1.5 at the counts of 4b, tail-4 mean ± SD over 4 seeds, Δ vs run 3 with seed-level t-interval; base_vs_lora_grid;
   filter keeps more base-SD illustrations ({filter_stats_base_calib.n_kept_total}) than LoRA images. (Tail AP / sens@95
   figures moved to backup.)
10. **Synthetic images & filtering** — sample_grid (real vs synthetic), filter_hist, kept counts per class.
11. **Limitations** — NLP label noise, prompt label = synthetic label, zero-shot filter passes non-radiographs,
    seeds (4 for runs 3/4/4b and ablations), general-domain generator.
12. **Conclusion** — one-sentence answer to the research question + what would change it.
Backup: tail AP + sens@95, calibration plot, split stats, compute/SU budget, guidance grids.
