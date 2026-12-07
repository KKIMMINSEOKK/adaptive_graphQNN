#!/usr/bin/env bash
# Uniform-weight graph neighbors everywhere (main strategy): main table, lambda sweep, SAGE encoder control.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; L=artifacts/planb/logs
study() { # tag config dataset seed
  $PY -m src.neighbor_study run --config config/planb_$2.yaml --phase final --tag $1 --policies artifacts/planb/$1_policies.json \
    --dataset $3 --seed $4 > $L/$1_$3_$4.log 2>&1 || echo FAIL $1 $3 $4
}
export -f study; export PY L
ALL="gcn:cora gcn:citeseer sage:cora_sh50 sage:cora_sh100 sage:chameleon sage:cora_rw100 sage:actor roman:roman_empire"
{ for t in main lamsweep; do for x in $ALL; do for s in 0 1 2 3 4; do echo $t ${x%%:*} ${x##*:} $s; done; done; done
  for d in cora citeseer; do for s in 0 1 2 3 4; do echo sagehomo sage $d $s; done; done; } | xargs -P 3 -L 1 bash -c 'study "$@"' _
for t in main lamsweep; do for c in gcn sage roman; do $PY -m src.neighbor_study analyze --config config/planb_$c.yaml --phase final --tag $t > $L/analyze_${t}_$c.log 2>&1; done; done
$PY -m src.neighbor_study analyze --config config/planb_sage.yaml --phase final --tag sagehomo > $L/analyze_sagehomo.log 2>&1
echo done
