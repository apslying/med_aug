#!/bin/bash
# Website image sprites (quiz, base-vs-LoRA pairs, denoising strips, guidance/LoRA grids). CPU only.
#SBATCH --job-name=medaug_webtiles
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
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
$PY website/make_tiles.py
echo "Done at $(date)"
