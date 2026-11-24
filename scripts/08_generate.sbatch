#!/bin/bash
# Stage 4.4: generation shard per array task. Usage: sbatch --array=0-7 scripts/08_generate.sbatch
# Base SD v1.5: sbatch --array=0-7 --export=ALL,LORA=none,TAG=base scripts/08_generate.sbatch
#SBATCH --job-name=medaug_gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --account=132686317110
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/user/hw987/logs/%x_%A_%a.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
PY=/scratch/user/hw987/.conda/envs/medaug/bin/python
export PYTHONPATH=~/med_aug/src
export HF_HOME=/scratch/user/hw987/.cache/huggingface TORCH_HOME=/scratch/user/hw987/.cache/torch
cd ~/med_aug
nvidia-smi --query-gpu=name,memory.total --format=csv || true
module load WebProxy
# LORA=none -> base SD v1.5 (an empty LORA would fall back to the default below)
LORA=${LORA:-/scratch/user/hw987/runs/med_aug/lora_sd15/step2000}
LORA_ARGS=(--lora "$LORA"); [[ $LORA == none ]] && LORA_ARGS=()
echo "LORA=$LORA TAG=${TAG:-raw}"
$PY -m medaug.generate "${LORA_ARGS[@]}" \
  --shard $SLURM_ARRAY_TASK_ID --n-shards ${N_SHARDS:-8} --tag ${TAG:-raw}
echo "Done at $(date)"
