# Diagnosis-guided synthetic augmentation — ResNet18 / RoentGen-v2

This folder contains the refactored notebook for the **second experimental track** of the CSCE 689 project. 

## Research question

Does selecting synthetic chest X-rays for diagnosed weak disease/demographic subgroups improve multi-label classification more than disease-balanced uniform synthetic selection?

## Main experiment

- NIH ChestX-ray14: 77,856 real training X-rays, 8,668 real validation X-rays, 25,596 held-out real test X-rays; patient-disjoint.
- ImageNet-pretrained ResNet18, 14 independent findings, 3 epochs per classifier.
- RoentGen-v2 pre-generated synthetic X-rays; 26,963 augmentation candidates scored with BiomedCLIP. Excluded bottom 5%, yielding 25,614 eligible candidates.
- Two 5,600-image selection arms: uniform across seven compatible disease labels, or targeted toward female Consolidation, ages 40–64 Pneumothorax, and under-40 Atelectasis.
- In synthetic training, labels missing from the source dataset were **masked**, not treated as confirmed negatives.
- All final evaluations used real held-out NIH test images; decision thresholds were selected on real validation data.

## Test macro Average Precision

| Model | Macro AP |
|---|---:|
| Baseline (ordinary BCE) | 0.2348 |
| Standard augmentation + class weighting | **0.2576** |
| Uniform synthetic augmentation | 0.2368 |
| Diagnosis-guided targeted augmentation | 0.2359 |

Targeting did not improve the 14-label macro AP over uniform synthetic augmentation. Targeted subgroup AP rose modestly in the three selected groups, but subgroup recall fell. These one-seed differences are exploratory rather than statistically established.

## Run the code

Open `notebooks/CSCE689_Targeted_Augmentation.ipynb` in Google Colab, authenticate to Hugging Face if needed, and connect Google Drive. The notebook expects the project folder at `/content/drive/MyDrive/CSCE689_Project` and uses `/content/csce689_work` for temporary cache. Work sequentially through the notebook sections. Dataset downloads, BiomedCLIP inference, and full training can take significant resources.

**Do not rerun training just to generate a report:** the complete results already live in the original `CSCE689_Project/results` and `figures` directories on Google Drive. Those original artifacts should be copied into this folder before final submission. The included summary CSVs are transcriptions, not substitutes for the original outputs.

## Refactoring scope and limitations

This version consolidates setup, dependencies and imports; removes exploratory previews, repeated dataset downloads and redundant status checks; standardizes headings and comments; and removes a one-image BiomedCLIP smoke test while retaining model initialization and the substantive computational steps. **It does not rewrite the training algorithms or recompute the published results.** Code was syntax-checked. Full reproducibility requires the Hugging Face datasets, Colab environment and stored results.

This is a **sequential research notebook**, not a standalone command-line package. The Python computations are intentionally kept in one consistent executable order, rather than split into pseudo-independent files that rely on notebook state.

## Project files

- `notebooks/CSCE689_Targeted_Augmentation.ipynb` — cleaned primary implementation
- `results/` — summary CSVs; add original detailed exports from Drive
- `figures/` — add original experiment figures from Drive
- `docs/REPORT_CONTRIBUTION.md` — prepared report section
- `docs/CELL_MAPPING.md` — mapping from original source cells to retained steps
- `requirements.txt` — Python dependencies
- `.gitignore` — excludes large data, model weights and sensitive local files
