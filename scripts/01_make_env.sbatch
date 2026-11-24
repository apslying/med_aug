#!/bin/bash
# Stage 1: create conda env on scratch and install pinned requirements.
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
module load Miniforge3
module load WebProxy
ENV=/scratch/user/hw987/.conda/envs/medaug
if [ ! -x "$ENV/bin/python" ]; then
  conda create -y -p "$ENV" python=3.11
fi
"$ENV/bin/python" -m pip install --upgrade pip
"$ENV/bin/python" -m pip install -r ~/med_aug/env/requirements.txt
"$ENV/bin/python" - <<'PY'
import torch, torchvision, diffusers, peft, open_clip, sklearn, transformers, pptx, imageio, pandas, pyarrow
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("torchvision", torchvision.__version__, "diffusers", diffusers.__version__, "peft", peft.__version__,
      "open_clip", open_clip.__version__, "transformers", transformers.__version__)
PY
"$ENV/bin/python" -m pip freeze > ~/med_aug/env/freeze.txt
echo "Done at $(date)"
