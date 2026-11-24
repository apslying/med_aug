#!/bin/bash
# Headless coding agent for ablations 2-3 (ablations/plan_ablations.md), on a CPU compute node.
# Claude runs in -p mode; each time it ends a turn, this loop resumes the SAME session (fixed --session-id)
# until wall time, ~/med_aug/ablations/STOP_AGENT exists, or ablations/PROGRESS_ABL.md says "## ABLATIONS DONE".
#SBATCH --job-name=med_aug_abl_agent
#SBATCH --account=132686317110
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out   # loop status

set -uo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

module purge
module load WebProxy   # compute nodes need the proxy to reach api.anthropic.com

PROJECT=~/med_aug
STOP_FILE=$PROJECT/ablations/STOP_AGENT
DONE_FILE=$PROJECT/ablations/PROGRESS_ABL.md
TRANSCRIPT=/scratch/user/hw987/logs/med_aug_abl_agent_${SLURM_JOB_ID}.jsonl
SESSION_ID=$(cat /proc/sys/kernel/random/uuid)   # fixed id: --continue could pick up another session in ~/med_aug
RESTART_DELAY=300
CLAUDE_BIN=$(ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude | sort -V | tail -1)
cd "$PROJECT"
echo "Session id: $SESSION_ID  transcript: $TRANSCRIPT"

HEADLESS_NOTE='
HEADLESS MODE: you are running non-interactively inside SLURM job '"$SLURM_JOB_ID"'
(ablations/agent_ablations.sbatch, 2 CPUs, no GPU) on a compute node. No human is watching. Background-task
notifications will NOT wake you, so do not use scripts/wait_job.sh. When you have nothing to do but wait for jobs,
update ablations/PROGRESS_ABL.md and end your turn; the wrapper resumes this conversation about every 5 minutes,
and you then check squeue/sacct. Do not sleep or poll in a loop. Do not scancel your own job '"$SLURM_JOB_ID"'.'

RESUME_PROMPT='Resumed by ablations/agent_ablations.sbatch. Check your SLURM jobs (squeue -u $USER, sacct), re-read
ablations/PROGRESS_ABL.md, and continue ablations/plan_ablations.md. If you are only waiting on jobs, update
ablations/PROGRESS_ABL.md and end your turn.'

run_claude() {
  "$CLAUDE_BIN" -p "$@" --permission-mode auto --output-format stream-json --verbose >> "$TRANSCRIPT" 2>&1
}

turn=0
while true; do
  if [[ -e $STOP_FILE ]]; then echo "$(date) STOP_AGENT found; exiting."; break; fi
  if [[ -e $DONE_FILE ]] && grep -q '^## ABLATIONS DONE' "$DONE_FILE"; then echo "$(date) ABLATIONS DONE; exiting."; break; fi

  turn=$((turn + 1))
  echo "$(date) turn $turn start"
  if (( turn == 1 )); then
    run_claude --session-id "$SESSION_ID" "$(cat ablations/KICKOFF.md)$HEADLESS_NOTE"
  else
    run_claude --resume "$SESSION_ID" "$RESUME_PROMPT"
  fi
  echo "$(date) turn $turn exited with code $?"
  sleep "$RESTART_DELAY"
done
echo "Done at $(date)"
