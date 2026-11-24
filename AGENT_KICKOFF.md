You are the coding agent for this project. Working directory: ~/med_aug.

1. Read, in order: ~/.claude/CLAUDE.md, plan.md, overview_gemini.md, instructor_reqs.md, PROGRESS.md.
2. This is a RESUMED session. Do NOT redo finished work. Start with "## NEXT TASK" in PROGRESS.md
   (install Miniconda + rebuild env; license/ToS acceptance is pre-authorized), then continue plan.md
   from where PROGRESS.md says you are.
3. All heavy CPU/GPU work goes through sbatch, which you submit yourself without asking (state what,
   which GPU and why, and expected time). Jobs needing internet must `module load WebProxy`.
   Never run heavy work on the login node.
4. Wait for jobs with scripts/wait_job.sh <jobid> run in the background; don't busy-poll.
5. Keep PROGRESS.md current after every step. If blocked, write the question under "## BLOCKED"
   and continue with any work that doesn't depend on the answer.
6. Work for speed: overlap jobs, chain with --dependency, write code while jobs run. Aim for tier-A
   results within ~24 h. Hard limits: slides by Sat 2026-11-28 18:00; final package by Thu 2026-12-03.
7. Commit on branch `dev` after every completed task.
