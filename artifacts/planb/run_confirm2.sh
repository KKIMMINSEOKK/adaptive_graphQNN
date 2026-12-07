#!/usr/bin/env bash
# Confirmation of the similarity-gated kNN evidence candidates (pilot: cora, cora_sh100, chameleon, cora_rw100;
# held out: citeseer, cora_sh50, actor, roman_empire). 5 seeds x 20 reps, tag confirm2.
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; J=${JOBS:-1}
(for x in "planb_gcn cora" "planb_gcn citeseer" "planb_sage cora_sh100" "planb_sage cora_sh50" "planb_sage chameleon" "planb_sage cora_rw100" "planb_sage actor" $EXTRA; do set -- $x; for s in 0 1 2 3 4; do echo config/$1.yaml $2 $s; done; done) |
  xargs -P $J -L 1 sh -c "[ -f artifacts/planb/\$(basename \$0 .yaml | sed s/planb_//)/neighbor_study/confirm2/\${1}_seed\$2.csv ] || $PY -m src.neighbor_study run --config \$0 --phase final --tag confirm2 --policies artifacts/planb/confirm2_policies.json --dataset \$1 --seed \$2 > artifacts/planb/logs/confirm2_\$1_\$2.log 2>&1 || echo FAIL \$1 \$2"
echo finished
