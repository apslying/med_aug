#!/bin/bash
# Stage 0: GPU visibility + outbound internet check from a compute node.
#SBATCH --job-name=medaug_smoke
#SBATCH --account=132686317110
#SBATCH --partition=gpu
#SBATCH --gres=gpu:t4:1            # smallest GPU; this job only checks visibility
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
module load Miniforge3
module load WebProxy   # compute nodes have no direct internet; this sets http(s)_proxy
nvidia-smi

check() { # name url
  code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 -L "$2" || echo FAIL)
  echo "NET $1 -> $code"
}
check pypi        https://pypi.org/simple/pip/
check pytorch     https://download.pytorch.org/whl/cu121/torch/
check huggingface https://huggingface.co/api/models/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
check sd15        https://huggingface.co/api/models/stable-diffusion-v1-5/stable-diffusion-v1-5
check nih_box     https://nihcc.app.box.com/v/ChestXray-NIHCC
check neurips     https://neurips.cc/
echo "Done at $(date)"
