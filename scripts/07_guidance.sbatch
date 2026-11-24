#!/bin/bash
# Stage 4.3-4.4: build prompts (train only) + guidance-scale grids per tail class from the final LoRA.
#SBATCH --job-name=medaug_guidance
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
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
$PY -m medaug.gen_prompts
$PY -m medaug.generate --lora ${LORA:-/scratch/user/hw987/runs/med_aug/lora_sd15/step2000} --guidance-grid 3 4 5 7
echo "Done at $(date)"
