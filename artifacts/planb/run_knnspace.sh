#!/usr/bin/env bash
# kNN-space ablation: which vectors define the kNN neighbor set of kNN evidence?
#   knn10 = PQC angles of the GNN model being measured, fknn10 = raw features,
#   mknn10 = PQC angles of a graph-free MLP + VQC model, knn10+rewired = random neighbors.
# 1. train the MLP + VQC models (config/planb_mlp_*.yaml), 2. neighbor study (tag knnspace), 3. analyze.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; L=artifacts/planb/logs
train() { # config dataset seed
  [ -f artifacts/planb/mlp/$1/models/$2/mlp_quantum/seed_$3/model.pt ] || \
  $PY -m src.train --config config/planb_mlp_$1.yaml --dataset $2 --encoder mlp --classifier quantum --seed $3 > $L/mlp_train_$2_$3.log 2>&1 || echo FAIL train $2 $3
}
study() { # config dataset seed
  $PY -m src.neighbor_study run --config config/planb_$1.yaml --phase final --tag knnspace --policies artifacts/planb/knnspace_policies.json \
    --dataset $2 --seed $3 > $L/knnspace_$2_$3.log 2>&1 || echo FAIL study $2 $3
}
export -f train study; export PY L
SMALL="gcn:cora gcn:citeseer sage:cora_sh100 sage:chameleon sage:cora_rw100"
for x in $SMALL; do for s in 0 1 2 3 4; do echo ${x%%:*} ${x##*:} $s; done; done | xargs -P 3 -L 1 bash -c 'train "$@"' _
for x in $SMALL; do for s in 0 1 2 3 4; do echo ${x%%:*} ${x##*:} $s; done; done | xargs -P 3 -L 1 bash -c 'study "$@"' _
for c in gcn sage; do $PY -m src.neighbor_study analyze --config config/planb_$c.yaml --phase final --tag knnspace > $L/analyze_knnspace_$c.log 2>&1; done
echo small-done
for s in 0 1 2 3 4; do echo roman roman_empire $s; done | xargs -P 2 -L 1 bash -c 'train "$@"' _
for s in 0 1 2 3 4; do echo roman roman_empire $s; done | xargs -P 3 -L 1 bash -c 'study "$@"' _
$PY -m src.neighbor_study analyze --config config/planb_roman.yaml --phase final --tag knnspace > $L/analyze_knnspace_roman.log 2>&1
echo done
