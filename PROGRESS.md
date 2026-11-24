## BLOCKED
- (Human, non-blocking) RoentGen-v2 is gated on MIMIC-CXR PhysioNet credentialing. If you are
  credentialed, accept the gate at https://huggingface.co/stanfordmimi/RoentGen-v2, save an HF token,
  and write "RoentGen-v2: ACCESS OK" here. Until then the agent uses SD v1.5 + LoRA.

## Status
Stage 0 done (see plan.md §3 Stage 0). Next: submit Stage 1 env + Stage 2.1 download together.

## SU ledger
| date | balance | delta | note |
|---|---|---|---|
| 2026-11-23 | 19999.62 | ~0.4 | smoke (T4) + net check (CPU) |

## Jobs
| id | name | GPU | why this GPU | elapsed | MaxRSS | state |
|---|---|---|---|---|---|---|
| 20666345 | medaug_smoke | T4 | trivial check | 00:00:01 | – | COMPLETED (no internet w/o proxy) |
| 20666348 | medaug_netcheck | none (short) | net only | <1 min | – | COMPLETED (all 200 with WebProxy) |

## Decisions/deviations from plan.md

## Results so far
