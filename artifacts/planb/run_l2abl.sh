#!/usr/bin/env bash
# Ablations of the default L2 kNN evidence policy (evidence|uni|lam=2+l2knn10):
#   kNN space: raw features (fl2knn10), graph-free MLP+VQC angles (ml2knn10), random neighbors (+rewired);
#   weights inside the kNN set: RBF of the angle distance (rbf) vs uniform.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; L=artifacts/planb/logs
train() { # config dataset seed
  [ -f artifacts/planb/mlp/$1/models/$2/mlp_quantum/seed_$3/model.pt ] || \
  $PY -m src.train --config config/planb_mlp_$1.yaml --dataset $2 --encoder mlp --classifier quantum --seed $3 > $L/mlp_train_$2_$3.log 2>&1 || echo FAIL train $2 $3
}
study() { # config dataset seed
  $PY -m src.neighbor_study run --config config/planb_$1.yaml --phase final --tag l2abl --policies artifacts/planb/l2abl_policies.json \
    --dataset $2 --seed $3 > $L/l2abl_$2_$3.log 2>&1 || echo FAIL study $2 $3
}
export -f train study; export PY L
# MLP + VQC models for the two datasets not in the earlier kNN-space ablation
for x in sage:cora_sh50 sage:actor; do for s in 0 1 2 3 4; do echo ${x%%:*} ${x##*:} $s; done; done | xargs -P 3 -L 1 bash -c 'train "$@"' _
ALL="gcn:cora gcn:citeseer sage:cora_sh50 sage:cora_sh100 sage:chameleon sage:cora_rw100 sage:actor roman:roman_empire"
for x in $ALL; do for s in 0 1 2 3 4; do echo ${x%%:*} ${x##*:} $s; done; done | xargs -P 3 -L 1 bash -c 'study "$@"' _
for c in gcn sage roman; do $PY -m src.neighbor_study analyze --config config/planb_$c.yaml --phase final --tag l2abl > $L/analyze_l2abl_$c.log 2>&1; done
echo done
