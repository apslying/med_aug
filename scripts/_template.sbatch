#!/bin/bash
# Verified base template for TAMU HPRC Grace. Copy to <project>/scripts/ and edit.
#SBATCH --job-name=smoke
#SBATCH --account=132686317110
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1          # or gpu:rtx:1 / gpu:t4:1 ; drop for CPU partitions
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out   # stdout+stderr

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "TMPDIR=$TMPDIR  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# --- Environment ---
module purge
module load Miniforge3
# source activate myenv          # env lives in /scratch/user/hw987/.conda/envs

# --- Work ---
nvidia-smi
python3 -c "import os; print('python ok, cpus:', len(os.sched_getaffinity(0)))"

echo "Done at $(date)"
