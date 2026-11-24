#!/bin/bash
# Submit the ablation agent as a SLURM job (survives SSH logout; no tmux needed).
set -euo pipefail
cd ~/med_aug
rm -f ablations/STOP_AGENT
JOB=$(sbatch --parsable ablations/agent_ablations.sbatch)
echo "Submitted agent job $JOB"
echo "Loop log:   /scratch/user/hw987/logs/med_aug_abl_agent_${JOB}.out"
echo "Transcript: /scratch/user/hw987/logs/med_aug_abl_agent_${JOB}.jsonl"
echo "Progress:   ~/med_aug/ablations/PROGRESS_ABL.md"
echo "Stop:       touch ~/med_aug/ablations/STOP_AGENT   (or scancel $JOB)"
