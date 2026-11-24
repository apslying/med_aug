#!/bin/bash
# Run the med_aug coding agent headless on a compute node (replaces the login-node tmux session).
# Claude runs in -p mode; each time it ends a turn, this loop resumes the same conversation with
# --continue until the wall-time limit, ~/med_aug/STOP_AGENT exists, or PROGRESS.md says "## ALL DONE".
#SBATCH --job-name=med_aug_agent
#SBATCH --account=132686317110
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out   # stdout+stderr (loop status)

set -uo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

module purge
module load WebProxy   # compute nodes need the proxy to reach api.anthropic.com

PROJECT=~/med_aug
STOP_FILE=$PROJECT/STOP_AGENT
TRANSCRIPT=/scratch/user/hw987/logs/med_aug_agent_${SLURM_JOB_ID}.jsonl
RESTART_DELAY=300        # seconds between turns; the agent ends its turn while only waiting on jobs
CLAUDE_BIN=$(ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude | sort -V | tail -1)
cd "$PROJECT"

HEADLESS_NOTE='
HEADLESS MODE (overrides item 4 above): you are running non-interactively inside SLURM job '"$SLURM_JOB_ID"'
(scripts/agent.sbatch, 2 CPUs, no GPU) on a compute node, not on a login node. There is no human watching and
no tmux. Background-task notifications will NOT wake you. When you have nothing to do but wait for jobs, update
PROGRESS.md and end your turn; the wrapper resumes this conversation with --continue about every 5 minutes, and
you then check squeue/sacct. Do not sleep or poll in a loop. Do not scancel your own job '"$SLURM_JOB_ID"'.
When the whole project is finished, write "## ALL DONE" in PROGRESS.md.
src/medaug/lora_train.py is untracked: the previous session was writing it when its login node went down. Review/finish it.'

RESUME_PROMPT='Resumed by scripts/agent.sbatch. Check the state of your SLURM jobs (squeue -u $USER, sacct), re-read
PROGRESS.md, and continue the plan. If you are still only waiting on jobs, update PROGRESS.md and end your turn.'

run_claude() {
  "$CLAUDE_BIN" -p "$@" --permission-mode auto --output-format stream-json --verbose >> "$TRANSCRIPT" 2>&1
}

turn=0
first_prompt="$(cat AGENT_KICKOFF.md)$HEADLESS_NOTE"
while true; do
  if [[ -e $STOP_FILE ]]; then echo "$(date) STOP_AGENT found; exiting."; break; fi
  if grep -q '^## ALL DONE' PROGRESS.md; then echo "$(date) PROGRESS.md says ALL DONE; exiting."; break; fi

  turn=$((turn + 1))
  echo "$(date) turn $turn start"
  if (( turn == 1 )); then
    run_claude "$first_prompt"
  else
    run_claude --continue "$RESUME_PROMPT"
  fi
  echo "$(date) turn $turn exited with code $?"
  sleep "$RESTART_DELAY"
done
echo "Done at $(date)"
