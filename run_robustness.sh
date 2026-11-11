#!/usr/bin/env bash
# Robustness experiments for neighbor-aware stopping (README section 5):
#   robustness_cora_rewire : Cora with 25-100% of edges rewired, GCN retrained
#   robustness_cora_mlp    : MLP encoder on Cora and the rewired graphs
#   robustness_policy_rewire: original Cora/CiteSeer models, policy neighbors rewired
# Policy sets are prespecified (no screening); see artifacts/robustness/*/selected_policies.json.
# Usage: CUDA_VISIBLE_DEVICES=0 ./run_robustness.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
JOBS="${JOBS:-3}"
export GQNN_THREADS="${GQNN_THREADS:-1}" OMP_NUM_THREADS="${GQNN_THREADS:-1}" PYTHONUNBUFFERED=1
L=artifacts/robustness/logs; mkdir -p "$L"
CR=config/robustness_cora_rewire.yaml; CM=config/robustness_cora_mlp.yaml; PR=config/robustness_policy_rewire.yaml
mkdir -p artifacts/robustness/cora_rewire/neighbor_study artifacts/robustness/cora_mlp/neighbor_study
for d in cora_rewire cora_mlp; do
  [ -f artifacts/robustness/$d/neighbor_study/selected_policies.json ] ||
    cp artifacts/neighbor_study/selected_policies.json artifacts/robustness/$d/neighbor_study/
done
par() { xargs -P "$JOBS" -L 1 sh -c "$1"; }
jobs_train() {
  for d in cora_rw25 cora_rw50 cora_rw75 cora_rw100; do for s in 0 1 2 3 4; do echo $CR $d gcn $s; done; done
  for d in cora cora_rw25 cora_rw50 cora_rw75 cora_rw100; do for s in 0 1 2 3 4; do echo $CM $d mlp $s; done; done
}
echo "[robustness] train"
jobs_train | par "\"$PYTHON\" -m src.train --config \$0 --dataset \$1 --encoder \$2 --classifier quantum --seed \$3 > $L/train_\$1_\$2_\$3.log 2>&1"
echo "[robustness] repository AS"
jobs_train | par "\"$PYTHON\" -m src.adaptive_shots --config \$0 --dataset \$1 --encoder \$2 --seed \$3 > $L/as_\$1_\$2_\$3.log 2>&1"
echo "[robustness] neighbor policies (confirmation protocol)"
{ jobs_train | awk '{print $1, $2, $4}'
  for d in cora citeseer; do for s in 0 1 2 3 4; do echo $PR $d $s; done; done; } |
  par "\"$PYTHON\" -m src.neighbor_study run --config \$0 --phase final --dataset \$1 --seed \$2 > $L/final_\$(basename \$0 .yaml)_\$1_\$2.log 2>&1"
echo "[robustness] analyze"
for c in $CR $CM $PR; do "$PYTHON" -m src.neighbor_study analyze --config $c --phase final; done
for c in $CR $CM; do "$PYTHON" -m src.aggregate --config $c; "$PYTHON" -m src.graph_stats --config $c; done
"$PYTHON" -m src.plot_robustness
