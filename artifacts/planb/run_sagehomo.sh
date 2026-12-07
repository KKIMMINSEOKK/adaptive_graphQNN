#!/usr/bin/env bash
# Encoder control: Cora / CiteSeer with the GraphSAGE encoder (as on the other 6 datasets),
# AS vs graph-neighbor evidence vs L2 kNN evidence; same protocol as confirm2 / knnmetric.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; L=artifacts/planb/logs
study() { # dataset seed
  $PY -m src.neighbor_study run --config config/planb_sage.yaml --phase final --tag sagehomo --policies artifacts/planb/sagehomo_policies.json \
    --dataset $1 --seed $2 > $L/sagehomo_$1_$2.log 2>&1 || echo FAIL study $1 $2
}
export -f study; export PY L
for d in cora citeseer; do for s in 0 1 2 3 4; do echo $d $s; done; done | xargs -P 3 -L 1 bash -c 'study "$@"' _
$PY -m src.neighbor_study analyze --config config/planb_sage.yaml --phase final --tag sagehomo > $L/analyze_sagehomo.log 2>&1
echo done
