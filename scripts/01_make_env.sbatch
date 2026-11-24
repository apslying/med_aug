#!/bin/bash
# Stage 1: install Miniconda on scratch (if missing), rebuild the medaug env, install pinned requirements.
#SBATCH --job-name=medaug_env
#SBATCH --account=132686317110
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
module load WebProxy

MINICONDA=/scratch/user/hw987/miniconda3
CONDA=$MINICONDA/bin/conda
ENV=/scratch/user/hw987/.conda/envs/medaug
# License / channel ToS acceptance pre-authorized by the human (PROGRESS.md, 2026-11-24).
export CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes

if [ ! -x "$CONDA" ]; then
  INSTALLER=/scratch/user/hw987/.cache/Miniconda3-latest-Linux-x86_64.sh
  mkdir -p "$(dirname "$INSTALLER")"
  curl -fsSL -o "$INSTALLER" https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash "$INSTALLER" -b -p "$MINICONDA"
fi
"$CONDA" --version
"$CONDA" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
"$CONDA" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

if [ -d "$ENV" ] && [ ! -f "$ENV/.medaug_ok" ]; then
  echo "Removing broken env $ENV"
  rm -rf "$ENV"
fi
if [ ! -x "$ENV/bin/python" ]; then
  "$CONDA" create -y -p "$ENV" python=3.11
fi
"$ENV/bin/python" -m pip install --upgrade pip
"$ENV/bin/python" -m pip install -r ~/med_aug/env/requirements.txt
"$ENV/bin/python" - <<'PY'
import torch, torchvision, diffusers, peft, open_clip, sklearn, transformers, accelerate, pptx, imageio, pandas, pyarrow
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from transformers import CLIPTextModel
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("torchvision", torchvision.__version__, "diffusers", diffusers.__version__, "peft", peft.__version__,
      "open_clip", open_clip.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__)
PY
touch "$ENV/.medaug_ok"
"$ENV/bin/python" -m pip freeze > ~/med_aug/env/freeze.txt
echo "Done at $(date)"
