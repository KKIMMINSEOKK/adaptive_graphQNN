#!/usr/bin/env bash
# Train every GNN + VQC model used by run_experiments.sh (5 seeds each). Seeds whose
# checkpoint already exists are skipped, so with the shipped checkpoints this does nothing.
#   GCN  + VQC : Cora, CiteSeer                                  (config/planb_gcn.yaml)
#   SAGE + VQC : Cora, CiteSeer, Cora-sh50/sh100/rw100, Chameleon, Actor (config/planb_sage.yaml)
#   SAGE + 10-qubit VQC : Roman-empire                            (config/planb_roman.yaml)
#   MLP  + VQC : graph-free controls for the kNN-space ablation   (config/planb_mlp_*.yaml)
# Usage: [PYTHON=python] [JOBS=3] ./run_train.sh
set -uo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python}" GQNN_THREADS="${GQNN_THREADS:-1}" OMP_NUM_THREADS="${GQNN_THREADS:-1}" PYTHONUNBUFFERED=1
JOBS="${JOBS:-3}"
export L=artifacts/planb/logs; mkdir -p "$L"

train() {  # config encoder dataset seed model_dir
  [ -f "$5/$3/$2_quantum/seed_$4/model.pt" ] && return 0
  "$PYTHON" -m src.train --config "config/$1.yaml" --dataset "$3" --encoder "$2" --classifier quantum --seed "$4" \
    > "$L/train_$1_$3_$4.log" 2>&1 || echo "FAIL train $1 $3 $4"
}
export -f train

{
  for d in cora citeseer; do echo planb_gcn gcn $d artifacts/models; done
  for d in cora citeseer cora_sh50 cora_sh100 cora_rw100 chameleon actor; do echo planb_sage sage $d artifacts/planb/sage/models; done
  for d in cora citeseer; do echo planb_mlp_gcn mlp $d artifacts/planb/mlp/gcn/models; done
  for d in cora_sh50 cora_sh100 cora_rw100 chameleon actor; do echo planb_mlp_sage mlp $d artifacts/planb/mlp/sage/models; done
  echo planb_mlp_roman mlp roman_empire artifacts/planb/mlp/roman/models
} | while read -r c e d m; do for s in 0 1 2 3 4; do echo "$c $e $d $s $m"; done; done |
  xargs -P "$JOBS" -L 1 bash -c 'train "$@"' _

# Roman-empire (10 qubits, full batch) needs most of a 24 GB GPU: one seed at a time.
for s in 0 1 2 3 4; do train planb_roman sage roman_empire "$s" artifacts/planb/roman/models; done
echo done
