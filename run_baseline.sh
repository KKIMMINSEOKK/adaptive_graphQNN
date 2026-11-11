#!/usr/bin/env bash
# End-to-end runner for the GNN + quantum classifier baseline.
# Usage: ./run_baseline.sh [config]   (default: config/baseline.yaml)
set -euo pipefail
cd "$(dirname "$0")"
CONFIG="${1:-config/baseline.yaml}"
PYTHON="${PYTHON:-python}"
export GQNN_THREADS="${GQNN_THREADS:-3}" OMP_NUM_THREADS="${GQNN_THREADS:-3}"  # single process, 3 threads

echo "[pipeline] [1/4] Training models (analytic readout)..."
"$PYTHON" -m src.train --config "$CONFIG" --all

echo "[pipeline] [2/4] Fixed-shot evaluation of quantum classifiers..."
"$PYTHON" -m src.finite_shots --config "$CONFIG" --all

echo "[pipeline] [3/4] Repository-style adaptive-shot evaluation..."
"$PYTHON" -m src.adaptive_shots --config "$CONFIG" --all

echo "[pipeline] [4/4] Aggregating across seeds..."
"$PYTHON" -m src.aggregate --config "$CONFIG"

echo "[pipeline] Done. See ./artifacts"
