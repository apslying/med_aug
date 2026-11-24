#!/bin/bash
# Stage 2.2-2.4: patient split (meta.parquet, split_stats.json) then stream tars -> uint8 memmaps + train norm stats.
#SBATCH --job-name=medaug_preprocess
#SBATCH --account=132686317110
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge

PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
export PYTHONPATH=~/med_aug/src
cd ~/med_aug
$PY -m medaug.split
$PY -m medaug.preprocess --workers 12
ls -l /scratch/user/hw987/data/med_aug/proc/
echo "Done at $(date)"
