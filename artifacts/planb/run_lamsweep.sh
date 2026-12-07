#!/usr/bin/env bash
# lambda sweep of evidence: L2 kNN (uni, l2knn10) and graph neighbors (gcn), lam in {0.5,1,2,3,5}; lam=0 is AS.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; L=artifacts/planb/logs
study() { # config dataset seed
  $PY -m src.neighbor_study run --config config/planb_$1.yaml --phase final --tag lamsweep --policies artifacts/planb/lamsweep_policies.json \
    --dataset $2 --seed $3 > $L/lamsweep_$2_$3.log 2>&1 || echo FAIL study $2 $3
}
export -f study; export PY L
ALL="gcn:cora gcn:citeseer sage:cora_sh50 sage:cora_sh100 sage:chameleon sage:cora_rw100 sage:actor roman:roman_empire"
for x in $ALL; do for s in 0 1 2 3 4; do echo ${x%%:*} ${x##*:} $s; done; done | xargs -P 3 -L 1 bash -c 'study "$@"' _
for c in gcn sage roman; do $PY -m src.neighbor_study analyze --config config/planb_$c.yaml --phase final --tag lamsweep > $L/analyze_lamsweep_$c.log 2>&1; done
echo done
