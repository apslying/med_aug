#!/bin/bash
# Stage 3/4 GPU sizing test on RTX 6000: 200 classifier steps (run-2 config) + 50 LoRA steps.
# Decides T4 vs RTX for classifier and LoRA (plan.md §3 downgrade rule).
#SBATCH --job-name=medaug_sizing
#SBATCH --account=132686317110
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
module load WebProxy   # SD v1.5 + DenseNet weights download on first use

PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
export PYTHONPATH=~/med_aug/src
export HF_HOME=/scratch/user/hw987/.cache/huggingface TORCH_HOME=/scratch/user/hw987/.cache/torch
cd ~/med_aug
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -m medaug.train --config configs/run2_aug.yaml --max-steps 200
$PY -m medaug.lora_train --sizing 50 --out /scratch/user/hw987/runs/med_aug/lora_sizing
echo "Done at $(date)"
