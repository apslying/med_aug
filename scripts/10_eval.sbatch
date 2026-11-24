#!/bin/bash
# Stage 5: metrics + 1000x patient bootstrap. Usage: sbatch scripts/10_eval.sbatch "run1_raw run2_aug ..." "run4_ours:run3_imb ..."
#SBATCH --job-name=medaug_eval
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
$PY -m medaug.eval --runs $1 --compare ${2:-} --n-jobs 16
echo "Done at $(date)"
