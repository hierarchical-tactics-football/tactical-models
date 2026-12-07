#!/usr/bin/env bash
# Dataset-expansion Step 0: does B3 still improve as training matches are added?
# Trains B3 (seed 0) on nested subsets of 1..5 training matches, same val (J03WN1).
# Each run gets the same gradient-step budget as the full schedule on 5 matches
# (60 epochs, patience 8), so small subsets aren't undertrained.
#
#   bash scripts/learning_curve.sh            # all five, sequentially (several hours)
#   bash scripts/learning_curve.sh 1 3        # only these subset sizes
#   python3 scripts/learning_curve_table.py   # summarize runs/lc_b3_k*_s0
set -euo pipefail
cd "$(dirname "$0")/.."
ORDER=(dfl_J03WMX dfl_J03WOH dfl_J03WOY dfl_J03WPY dfl_J03WQQ)   # nested: k = first k
SIZES=("${@:-1 2 3 4 5}")
for k in ${SIZES[@]}; do
  epochs=$(( (60 * 5 + k - 1) / k ))
  patience=$(( (8 * 5 + k - 1) / k ))
  out="runs/lc_b3_k${k}_s0"
  if [[ -f "$out/done" ]]; then echo "k=$k: done, skipping"; continue; fi
  echo "=== k=$k matches: ${ORDER[*]:0:k} (epochs $epochs, patience $patience)"
  python3 htf/train.py --core b3 --seed 0 --epochs "$epochs" --patience "$patience" \
    --train-matches "${ORDER[@]:0:k}" --out "$out" 2>&1 | tee "$out.log"
  touch "$out/done"
done
