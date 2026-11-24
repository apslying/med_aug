#!/bin/bash
# Block until a SLURM job leaves the queue, then print its accounting. Run in background.
set -euo pipefail
JOB=${1:?usage: wait_job.sh <jobid> [poll_seconds]}
POLL=${2:-120}
while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do sleep "$POLL"; done
sacct -j "$JOB" --format=JobID,JobName%20,State,Elapsed,MaxRSS,ExitCode
seff "$JOB" || true
