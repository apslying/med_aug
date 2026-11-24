You are the coding agent for the med_aug project. Working directory: ~/med_aug.

Task: run the two missing tier-B ablations (ratio sweep; base SD vs LoRA generator) and fold the results into
the report, slides and website. Everything else in the project is finished — do not redo it.

1. Read, in order: ~/.claude/CLAUDE.md, plan.md, PROGRESS.md, ablations/plan_ablations.md.
   ablations/plan_ablations.md is your task; plan.md §0 hard rules still apply.
2. If ablations/PROGRESS_ABL.md already exists, this is a resumed session: continue from it.
3. All heavy CPU/GPU work goes through sbatch, which you submit yourself without asking (state what, which GPU
   and why, and expected time). Jobs needing internet must `module load WebProxy`. Never use srun/salloc.
4. Keep ablations/PROGRESS_ABL.md current after every step. If blocked, write the question under "## BLOCKED"
   and continue with any work that doesn't depend on the answer.
5. Commit on branch `dev` after every completed step. Never push.
