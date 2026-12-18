#!/usr/bin/env bash
# Finite-shot policy experiments on the trained models (5 seeds x 20 measurement
# repetitions, common random numbers across policies), then the matched-budget analysis.
# Each experiment is a policy list config/policies/<tag>.json; results go to
# artifacts/planb/{gcn,sage,roman}/neighbor_study/<tag>/ (report_test.csv = summary table).
#   main      : AS vs graph-neighbor evidence vs L2 angle-kNN evidence (main results)
#   knnmetric : kNN distance on the angles: cosine / L2 / L1
#   l2abl     : kNN space (angles / raw features / graph-free MLP angles / random) and RBF weights
#   uniw      : graph neighbors with GCN-normalized vs uniform weights
#   lamsweep  : lambda in {0.5, 1, 2, 3, 5} for both neighbor sets
#   sagehomo  : encoder control, GraphSAGE models on Cora / CiteSeer
#   compat    : (optional, results not shipped) heterophily modeled with a class-compatibility
#               matrix H instead of choosing similar neighbors (compat_own)
# Usage: [PYTHON=python] [JOBS=3] ./run_experiments.sh [tag ...]   (default: all but compat)
set -uo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python}" GQNN_THREADS="${GQNN_THREADS:-1}" OMP_NUM_THREADS="${GQNN_THREADS:-1}" PYTHONUNBUFFERED=1
JOBS="${JOBS:-3}"
export L=artifacts/planb/logs; mkdir -p "$L"
TAGS="${*:-main knnmetric l2abl uniw lamsweep sagehomo}"
ALL="gcn:cora gcn:citeseer sage:cora_sh50 sage:cora_sh100 sage:chameleon sage:cora_rw100 sage:actor roman:roman_empire"

study() {  # tag config dataset seed
  "$PYTHON" -m src.neighbor_study run --config "config/planb_$2.yaml" --tag "$1" \
    --dataset "$3" --seed "$4" > "$L/$1_$2_$3_$4.log" 2>&1 || echo "FAIL $1 $2 $3 $4"
}
export -f study

for t in $TAGS; do
  if [ "$t" = sagehomo ]; then sets="sage:cora sage:citeseer"; cfgs="sage"; else sets="$ALL"; cfgs="gcn sage roman"; fi
  for x in $sets; do for s in 0 1 2 3 4; do echo "$t ${x%%:*} ${x##*:} $s"; done; done | xargs -P "$JOBS" -L 1 bash -c 'study "$@"' _
  for c in $cfgs; do
    "$PYTHON" -m src.neighbor_study analyze --config "config/planb_$c.yaml" --tag "$t" > "$L/analyze_${t}_$c.log" 2>&1
  done
  echo "done $t"
done
