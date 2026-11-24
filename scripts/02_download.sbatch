#!/bin/bash
# Stage 2.1: download the 12 NIH ChestX-ray14 image tars from the official NIH Box folder.
# File IDs/sizes come from the folder listing at https://nihcc.app.box.com/v/ChestXray-NIHCC/folder/37178474737
# (metadata CSV + official split lists were fetched the same way on 2026-11-23).
#SBATCH --job-name=medaug_download
#SBATCH --account=132686317110
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/user/hw987/logs/%x_%j.out

set -uo pipefail
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
module purge
module load WebProxy
cd /scratch/user/hw987/data/med_aug/raw
BASE='https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id='
cat > manifest.txt <<'M'
images_001.tar.gz f_219764235225 2008470987
images_002.tar.gz f_219767703471 3952623504
images_003.tar.gz f_219770039352 3929234850
images_004.tar.gz f_221185642661 3838903983
images_005.tar.gz f_219776556743 3935496531
images_006.tar.gz f_219777758783 3986301172
images_007.tar.gz f_220610700915 4016328426
images_008.tar.gz f_219776273384 4018347353
images_009.tar.gz f_219782291318 4111327929
images_010.tar.gz f_219781375034 4181556296
images_011.tar.gz f_219777519815 4187084020
images_012.tar.gz f_219778785923 2914187733
M
fetch() { # name id size
  local name=$1 id=$2 size=$3
  if [ -f "$name" ] && [ "$(stat -c %s "$name")" = "$size" ]; then echo "SKIP $name (complete)"; return 0; fi
  for attempt in 1 2 3; do
    local t0=$(date +%s)
    curl -sSL --retry 3 --retry-delay 10 -C - -o "$name" "${BASE}${id}"
    local got=$(stat -c %s "$name" 2>/dev/null || echo 0) dt=$(( $(date +%s) - t0 ))
    echo "$(date +%T) $name attempt $attempt: $got / $size bytes in ${dt}s ($(( got / (dt+1) / 1048576 )) MB/s)"
    [ "$got" = "$size" ] && return 0
    [ "$got" -gt "$size" ] && rm -f "$name"
  done
  echo "FAIL $name"; return 1
}
export -f fetch; export BASE
# progress logger: total bytes on disk every 60 s
( while sleep 60; do echo "$(date +%T) PROGRESS $(du -cb images_*.tar.gz 2>/dev/null | tail -1 | cut -f1) bytes"; done ) &
MON=$!
xargs -P 6 -L 1 bash -c 'fetch "$0" "$1" "$2"' < manifest.txt
STATUS=$?
kill $MON
ls -l images_*.tar.gz
echo "xargs exit $STATUS. Done at $(date)"
exit $STATUS
