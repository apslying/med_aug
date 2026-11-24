#!/bin/bash
# Stage 4.2: LoRA fine-tune SD v1.5 UNet on NIH train subset (2000 steps, ckpt + grid at 1000).
#SBATCH --job-name=medaug_lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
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
module load WebProxy
OUT=/scratch/user/hw987/runs/med_aug/lora_sd15
if [ -n "${RESUME_STEP:-}" ]; then
  # resume from $OUT/step$RESUME_STEP; if resuming fails for any reason, retrain from scratch
  $PY -m medaug.lora_train --max-steps ${MAX_STEPS:-2000} --save-every 1000 --out $OUT \
      --resume $OUT/step$RESUME_STEP --resume-step $RESUME_STEP \
    || { echo "RESUME FAILED -> training from scratch"; $PY -m medaug.lora_train --max-steps ${MAX_STEPS:-2000} --save-every 1000 --out $OUT; }
else
  $PY -m medaug.lora_train --max-steps ${MAX_STEPS:-2000} --save-every 1000 --out $OUT
fi
echo "Done at $(date)"
