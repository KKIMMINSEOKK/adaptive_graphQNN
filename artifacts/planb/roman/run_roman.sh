#!/usr/bin/env bash
# Roman-empire held-out check: train 5 seeds (2 at a time on GPU 0), confirm the 6 policies, analyze.
set -e
cd /home/end423/codes/principles_of_deep_learning/GraphQNN
export CUDA_VISIBLE_DEVICES=0 GQNN_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/home/end423/miniconda3/envs/qiskit/bin/python; C=config/planb_roman.yaml; L=artifacts/planb/roman/logs
printf "%s\n" 0 1 2 3 4 | xargs -P 2 -I{} sh -c "[ -f artifacts/planb/roman/models/roman_empire/sage_quantum/seed_{}/model.pt ] || $PY -m src.train --config $C --dataset roman_empire --encoder sage --classifier quantum --seed {} > $L/train_{}.log 2>&1"
grep -h Saved $L/train_*.log
printf "%s\n" 0 1 2 3 4 | xargs -P 3 -I{} sh -c "$PY -m src.neighbor_study run --config $C --phase final --dataset roman_empire --seed {} > $L/final_{}.log 2>&1"
$PY -m src.neighbor_study analyze --config $C --phase final > $L/analyze_final.log 2>&1
echo done
