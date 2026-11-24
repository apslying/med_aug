#!/bin/bash
# Stage 3/5: one classifier run. Usage: sbatch [--gres=gpu:rtx:1] scripts/05_train.sbatch configs/runN.yaml
# Default GPU T4; override on the sbatch command line per the sizing test.
#SBATCH --job-name=medaug_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --account=132686317110
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
export PYTHONPATH=~/med_aug/src
export HF_HOME=/scratch/user/hw987/.cache/huggingface TORCH_HOME=/scratch/user/hw987/.cache/torch
cd ~/med_aug
nvidia-smi --query-gpu=name,memory.total --format=csv || true
module load WebProxy   # torchvision DenseNet weights (cached after first download)
CFG=${1:?config yaml}
$PY -m medaug.train --config "$CFG"
echo "Done at $(date)"
