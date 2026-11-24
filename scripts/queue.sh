#!/usr/bin/env bash
# Next runs, in priority order (plan.md, "Next variants"). Each is the full schedule, seed 0
# unless noted; about 25 min each on an M-series Mac at 23-32 s/epoch, 12 runs ~ 5 h.
#
#   bash scripts/queue.sh             # run everything, skipping runs that already have final_val.txt
#   bash scripts/queue.sh --dry-run   # print the commands only
#
# Keeps the Mac awake (caffeinate) while it runs. Logs go to runs/<name>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
DRY=${1:-}
SCHED="--epochs 60 --patience 8"

run() {  # run <name> <args...>
  local name=$1; shift
  local cmd="python3 htf/train.py $* $SCHED --out runs/$name"
  if [[ "$DRY" == "--dry-run" ]]; then echo "$cmd"; return; fi
  if [[ -f "runs/$name/final_val.txt" && -f "runs/$name/.done" ]]; then echo "skip $name (done)"; return; fi
  mkdir -p runs
  echo "=== $name: $cmd"
  caffeinate -dims $cmd > "runs/$name.log" 2>&1 && touch "runs/$name/.done"
  tail -n 6 "runs/$name.log"
}

# 1. B3 + history control (does HRM + history's ball gain come from the history alone?)
for s in 0 1 2; do run b3hist_s${s}_full --core b3 --history --seed $s; done
# 2. Temporal read in the encoder (single-vector bottleneck), every core
for c in b3 lstm hrm; do run ${c}temporal_s0_full --core $c --temporal-read --seed 0; done
# 3. Match context for the cores that don't read it
for c in b3 lstm; do run ${c}ctx_s0_full --core $c --context --seed 0; done
# 4. Cosine LR schedule
for c in b3 hrm; do run ${c}cos_s0_full --core $c --lr-schedule cosine --seed 0; done
# 5. HRM size probe (N_c = 3 and 1; default 2)
for n in 3 1; do run hrmnc${n}_s0_full --core hrm --cycles $n --seed 0; done
