#!/bin/bash
# Build submission.zip on scratch: report, slides, website, code, results, figures. No data/checkpoints/synthetic shards.
set -euo pipefail
cd ~/med_aug
OUT=/scratch/user/hw987/med_aug_submission.zip
STAGE=$(mktemp -d /scratch/user/hw987/.cache/submission.XXXX)
mkdir -p "$STAGE/med_aug"
cp -r README.md LINKS.md src scripts configs env demo results figures report slides website "$STAGE/med_aug/"
find "$STAGE/med_aug" \( -name "__pycache__" -o -name "*.aux" -o -name "*.log" -o -name "*.fls" -o -name "*.fdb_latexmk" \
  -o -name "*.nav" -o -name "*.snm" -o -name "*.toc" -o -name "*.vrb" -o -name "*.blg" -o -name "zz.*" -o -name "*.dfu" -o -name "hyperref.cfg" -o -name "gettitlestring.cfg" -o -name "rerunfilecheck.cfg" -o -name "c.tex" \) -prune -exec rm -rf {} +
rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" med_aug)
rm -rf "$STAGE"
ls -la "$OUT"; unzip -l "$OUT" | tail -1
