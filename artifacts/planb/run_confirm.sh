set -e
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
(for x in "planb_gcn cora" "planb_gcn citeseer" "planb_sage cora_sh100" "planb_sage cora_sh50" "planb_sage chameleon" "planb_sage cora_rw100" "planb_sage actor"; do set -- $x; for s in 0 1 2 3 4; do echo config/$1.yaml $2 $s; done; done) |  xargs -P 3 -L 1 sh -c "/home/end423/miniconda3/envs/qiskit/bin/python -m src.neighbor_study run --config \$0 --phase final --tag confirm --dataset \$1 --seed \$2 > artifacts/planb/logs/confirm_\$1_\$2_\$(basename \$0 .yaml).log 2>&1"
for c in planb_gcn planb_sage; do /home/end423/miniconda3/envs/qiskit/bin/python -m src.neighbor_study analyze --config config/$c.yaml --phase final --tag confirm > artifacts/planb/logs/analyze_confirm_$c.log 2>&1; done
echo done
