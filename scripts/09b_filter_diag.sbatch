#!/bin/bash
# Diagnostic: nearest-neighbour BiomedCLIP similarity, real train vs synthetic (calibrates dedup).
#SBATCH --job-name=medaug_filterdiag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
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
module load WebProxy
$PY -m medaug.filter_diag --n-real 3000
echo "Done at $(date)"
