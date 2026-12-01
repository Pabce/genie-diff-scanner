#!/bin/zsh
# Fill the check-4 matrix of one tune, one (probe, target) process at a time,
# each under the memory guard. Resumable: a case already in the summary is skipped.
#   validation/run_check4.sh TUNE REFERENCE.json SUMMARY.json "NOTE" [PROBES...]
set -u
tune=$1; reference=$2; summary=$3; note=$4; shift 4
probes=(12 -12 14 -14)
(( $# > 0 )) && probes=($@)
targets=(1000010010 1000000010 1000060120 1000080160 1000180400 1000260560)
cd ${0:A:h}/.. || exit 1
for probe in $probes; do
  for target in $targets; do
    if [[ -f $summary ]] && .venv/bin/python -c "import json,sys; sys.exit(0 if '$probe|$target' in json.load(open('$summary'))['cases'] else 1)"; then
      echo "[$(date +%H:%M:%S)] $probe $target already done"; continue
    fi
    echo "[$(date +%H:%M:%S)] $probe $target"
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python validation/check4_matrix.py \
      --tune $tune --reference $reference --probe $probe --target $target --out $summary --note "$note" 2>&1 | grep -v "^WARNING" | tail -2
  done
done
echo "[$(date +%H:%M:%S)] done"
