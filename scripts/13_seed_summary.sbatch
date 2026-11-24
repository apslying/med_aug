#!/bin/bash
# Seed replicates: per-seed paired comparisons (eval.py) + seed-level summary (seed_summary.py).
# Usage: sbatch --export=ALL,RUNS=run1_raw+run2_aug,COMPARE=run4_ours:run3_imb+run5_bce_syn:run2_aug scripts/10_eval.sbatch
# Lists are "+"-separated env vars (space-separated args arrived split).
#SBATCH --job-name=medaug_seeds
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --account=132686317110
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
export PYTHONPATH=~/med_aug/src
cd ~/med_aug
COMPARE=${COMPARE:-}; echo "RUNS=$RUNS COMPARE=$COMPARE"
$PY -m medaug.eval --runs ${RUNS//+/ } --compare ${COMPARE//+/ } --n-jobs 16
$PY -m medaug.seed_summary
echo "Done at $(date)"
