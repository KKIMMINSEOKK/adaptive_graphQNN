#!/usr/bin/env bash
# Plan B (README section 7): heterophily-aware neighbor policies.
#   1. train GraphSAGE + VQC where no checkpoint exists (copies of artifacts/fair_encoder are reused)
#   2. screen the planb grid (validation, 2 seeds x 4 reps) for SAGE and for the GCN Cora/CiteSeer models
#   3. select one configuration per family on validation gains pooled over all datasets
#   4. confirm on test with fresh randomness (5 seeds x 20 reps)
# Usage: CUDA_VISIBLE_DEVICES=0 ./run_planb.sh [stage ...]   (stages: train screen select final; default all)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
JOBS="${JOBS:-3}"
export GQNN_THREADS="${GQNN_THREADS:-1}" OMP_NUM_THREADS="${GQNN_THREADS:-1}" PYTHONUNBUFFERED=1
S=config/planb_sage.yaml; G=config/planb_gcn.yaml
L=artifacts/planb/logs; mkdir -p "$L"
STAGES="${*:-train screen select final}"
par() { xargs -P "$JOBS" -L 1 sh -c "$1"; }
sage_ds() { "$PYTHON" -c "from src.common import load_config; print(' '.join(load_config('$S')['data']['datasets']))"; }
jobs_for() {  # $1 = phase seeds: "0 1" or "0 1 2 3 4"
  for d in $(sage_ds); do for s in $1; do echo $S $d $s; done; done
  for d in cora citeseer; do for s in $1; do echo $G $d $s; done; done
}
for stage in $STAGES; do
  case $stage in
  train)
    for d in $(sage_ds); do for s in 0 1 2 3 4; do echo $d $s; done; done |
      par "\"$PYTHON\" -m src.train --config $S --dataset \$0 --encoder sage --classifier quantum --seed \$1 > $L/train_\$0_\$1.log 2>&1" ;;
  screen)
    jobs_for "0 1" | par "\"$PYTHON\" -m src.neighbor_study run --config \$0 --phase screen --dataset \$1 --seed \$2 > $L/screen_\$(basename \$0 .yaml)_\$1_\$2.log 2>&1"
    for c in $S $G; do "$PYTHON" -m src.neighbor_study analyze --config $c --phase screen > $L/analyze_screen_$(basename $c .yaml).log; done ;;
  select)
    "$PYTHON" -m src.neighbor_study select --config $S | tee $L/select.log
    cp artifacts/planb/sage/neighbor_study/selected_policies.json artifacts/planb/gcn/neighbor_study/ ;;
  final)
    jobs_for "0 1 2 3 4" | par "\"$PYTHON\" -m src.neighbor_study run --config \$0 --phase final --dataset \$1 --seed \$2 > $L/final_\$(basename \$0 .yaml)_\$1_\$2.log 2>&1"
    for c in $S $G; do "$PYTHON" -m src.neighbor_study analyze --config $c --phase final > $L/analyze_final_$(basename $c .yaml).log; done
    "$PYTHON" -m src.graph_stats --config $S ;;
  esac
done
