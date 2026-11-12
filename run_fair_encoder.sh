#!/usr/bin/env bash
# Heterophily-appropriate encoder (README section 6): GraphSAGE + VQC on Cora, rewired
# Cora (75/100%) and Actor, with the same prespecified policy sets as the GCN runs.
# Usage: CUDA_VISIBLE_DEVICES=0 ./run_fair_encoder.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
JOBS="${JOBS:-3}"
export GQNN_THREADS="${GQNN_THREADS:-1}" OMP_NUM_THREADS="${GQNN_THREADS:-1}" PYTHONUNBUFFERED=1
L=artifacts/fair_encoder/logs; mkdir -p "$L"
FC=config/fair_sage_cora.yaml; FA=config/fair_sage_actor.yaml
for d in cora actor; do
  src=artifacts/neighbor_study/selected_policies.json
  [ $d = actor ] && src=artifacts/heterophily/neighbor_study/selected_policies.json
  mkdir -p artifacts/fair_encoder/$d/neighbor_study
  [ -f artifacts/fair_encoder/$d/neighbor_study/selected_policies.json ] || cp $src artifacts/fair_encoder/$d/neighbor_study/
done
par() { xargs -P "$JOBS" -L 1 sh -c "$1"; }
jobs_all() {
  for s in 0 1 2 3 4; do echo $FA actor $s; done
  for d in cora cora_rw75 cora_rw100; do for s in 0 1 2 3 4; do echo $FC $d $s; done; done
}
echo "[fair_encoder] train"
jobs_all | par "\"$PYTHON\" -m src.train --config \$0 --dataset \$1 --encoder sage --classifier quantum --seed \$2 > $L/train_\$1_\$2.log 2>&1"
echo "[fair_encoder] repository AS"
jobs_all | par "\"$PYTHON\" -m src.adaptive_shots --config \$0 --dataset \$1 --encoder sage --seed \$2 > $L/as_\$1_\$2.log 2>&1"
echo "[fair_encoder] neighbor policies (confirmation protocol)"
jobs_all | par "\"$PYTHON\" -m src.neighbor_study run --config \$0 --phase final --dataset \$1 --seed \$2 > $L/final_\$1_\$2.log 2>&1"
echo "[fair_encoder] analyze"
for c in $FC $FA; do
  "$PYTHON" -m src.neighbor_study analyze --config $c --phase final
  "$PYTHON" -m src.aggregate --config $c
  "$PYTHON" -m src.graph_stats --config $c
done
