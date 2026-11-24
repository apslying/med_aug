## BLOCKED
- (Human, non-blocking) RoentGen-v2 is gated on MIMIC-CXR PhysioNet credentialing. If you are
  credentialed, accept the gate at https://huggingface.co/stanfordmimi/RoentGen-v2, save an HF token,
  and write "RoentGen-v2: ACCESS OK" here. Until then the agent uses SD v1.5 + LoRA.

## Status
- Stage 0 done. Stage 1 env job 20666719 and Stage 2.1 download job 20666721 running (submitted 2026-11-23).
- Metadata (Data_Entry_2017_v2020.csv, train_val_list.txt 86,524 lines, test_list.txt 25,596 lines, BBox_List_2017.csv,
  batch_download_zips.py) fetched from the official NIH Box folder on the login node (small files) → data/raw/.
- Next: write src/ (split, preprocess, train, eval, LoRA, generate, filter) while jobs run.

## SU ledger
| date | balance | delta | note |
|---|---|---|---|
| 2026-11-23 | 19999.62 | ~0.4 | smoke (T4) + net check (CPU) |

## Jobs
| id | name | GPU | why this GPU | elapsed | MaxRSS | state |
|---|---|---|---|---|---|---|
| 20666345 | medaug_smoke | T4 | trivial check | 00:00:01 | – | COMPLETED (no internet w/o proxy) |
| 20666348 | medaug_netcheck | none (short) | net only | <1 min | – | COMPLETED (all 200 with WebProxy) |
| 20666719 | medaug_env | none (short, 8c/16G) | pip/conda only | est 20–40 min | | RUNNING |
| 20666721 | medaug_download | none (medium, 8c/8G) | network bound, 6 parallel curls | est 0.5–2 h | | RUNNING |

## Decisions/deviations from plan.md
- Data source: official NIH Box folder (https://nihcc.app.box.com/v/ChestXray-NIHCC). Tars downloaded via Box
  shared-file endpoint using file IDs from the public folder listing (images folder 37178474737); each file's byte
  size is checked against the size Box lists. (The static links in batch_download_zips.py are kept in data/raw/ as backup.)

## Results so far
