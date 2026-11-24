# Controlled Generative Augmentation for Long-Tailed Multi-Label CXR Classification

Does adding filtered, diffusion-generated images of the four rarest NIH ChestX-ray14 findings (Hernia, Pneumonia,
Fibrosis, Edema) help a DenseNet-121 classifier beyond a reweighted loss? Evaluated on the official test list with
1,000× patient-level bootstrap intervals.

## Layout
- `src/medaug/` — `split.py`, `preprocess.py`, `data.py`, `train.py`, `lora_train.py`, `gen_prompts.py`,
  `generate.py`, `filter_biomedclip.py`, `eval.py`, `metrics.py`
- `configs/` — one YAML per classifier run (`run1_raw` … `run5_bce_syn`)
- `scripts/` — SLURM jobs in pipeline order (`NN_*.sbatch`), `texenv.sh` for LaTeX on HPRC
- `results/` — all metrics as JSON/CSV (every number in report/slides/website comes from here)
- `figures/make_figures.py`, `report/` (NeurIPS 2025 style), `slides/` (Beamer + editable PPTX), `website/`, `demo/`

## Environment
`sbatch scripts/01_make_env.sbatch` installs Miniconda on scratch and the env at
`/scratch/user/hw987/.conda/envs/medaug` (Python 3.11, `env/requirements.txt`; exact versions in `env/freeze.txt`).
Compute nodes need `module load WebProxy` for downloads (already in the scripts).

## Data
NIH ChestX-ray14 from the official NIH Clinical Center Box folder (https://nihcc.app.box.com/v/ChestXray-NIHCC):
12 `images_*.tar.gz`, `Data_Entry_2017_v2020.csv`, `train_val_list.txt`, `test_list.txt` → `data/raw/`.

## Reproduce (in order; chain with `--dependency=afterok:<id>`)
```bash
sbatch scripts/01_make_env.sbatch                      # env (CPU)
sbatch scripts/02_download.sbatch                      # 12 tars (CPU, network)
sbatch scripts/03_preprocess.sbatch                    # patient split + uint8 memmaps (CPU)
sbatch scripts/04_sizing.sbatch                        # speed/memory test (GPU)
for c in run1_raw run2_aug run3_imb; do sbatch scripts/05_train.sbatch configs/$c.yaml; done
sbatch scripts/06_lora.sbatch                          # LoRA on SD v1.5, 2000 steps (T4)
sbatch scripts/07_guidance.sbatch                      # prompts + guidance grids
sbatch --array=0-7 scripts/08_generate.sbatch          # 4,950 synthetic images, 8 shards
sbatch scripts/09_filter.sbatch                        # BiomedCLIP filter -> data/synth/filtered.npz
for c in run4_ours run5_bce_syn; do sbatch scripts/05_train.sbatch configs/$c.yaml; done
sbatch --export=ALL,RUNS=run1_raw+run2_aug+run3_imb+run4_ours+run5_bce_syn,COMPARE=run4_ours:run3_imb scripts/10_eval.sbatch
sbatch scripts/11_gifs.sbatch                          # website denoising GIFs
```
Then (light, CPU):
```bash
export PYTHONPATH=src; PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
$PY figures/make_figures.py --images && $PY report/make_tables.py && $PY slides/make_pptx.py && $PY website/build.py
source scripts/texenv.sh && (cd report && latexmk -pdf main.tex) && (cd slides && latexmk -pdf slides.tex)
```

## Demo
`demo/demo.py` generates 4 synthetic images from a prompt and classifies 4 real test images (< 2 min on one T4).
See `demo/RECORD_DEMO.md` for recording steps.
