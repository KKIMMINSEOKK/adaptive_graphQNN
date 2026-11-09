#!/usr/bin/env bash
# Neighbor-aware adaptive-shot study: screening -> selection -> confirmation.
# Requires trained checkpoints (./run_baseline.sh). Usage: ./run_neighbor_study.sh [config]
set -euo pipefail
cd "$(dirname "$0")"
CONFIG="${1:-config/baseline.yaml}"
PYTHON="${PYTHON:-python}"
JOBS="${JOBS:-10}"

run_phase() {
  local phase="$1"; shift
  for d in cora citeseer; do for s in "$@"; do echo "$d $s"; done; done |
    OMP_NUM_THREADS=4 xargs -P "$JOBS" -L 1 sh -c \
      "\"$PYTHON\" -m src.neighbor_study run --config \"$CONFIG\" --phase $phase --dataset \$0 --seed \$1"
}

echo "[neighbor_study] [1/3] Screening (seeds 0-1, 4 reps, ~1000 policies)..."
run_phase screen 0 1
"$PYTHON" -m src.neighbor_study analyze --config "$CONFIG" --phase screen

echo "[neighbor_study] [2/3] Selecting candidates on validation nodes..."
"$PYTHON" -m src.neighbor_study select --config "$CONFIG"

echo "[neighbor_study] [3/3] Confirmation (all seeds, 20 reps, fresh randomness, test nodes)..."
run_phase final 0 1 2 3 4
"$PYTHON" -m src.neighbor_study analyze --config "$CONFIG" --phase final
