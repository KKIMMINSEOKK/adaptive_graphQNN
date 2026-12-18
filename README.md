# Neighbor-aware adaptive-shot inference for GNN + VQC node classification

A hybrid node classifier (GNN encoder -> variational quantum circuit -> classical head)
must measure its circuit many times per node at inference. The adaptive-shot rule (AS)
of [AdaptiveShot_HybridQAD_Framework](https://github.com/msudipto/AdaptiveShot_HybridQAD_Framework)
(arXiv:2610.05835) stops measuring a node once its **own** estimate is confident enough.
This repository asks whether a node can stop earlier by also looking at the intermediate
measurements of **other nodes whose circuit output should be similar**, and when the graph
itself supplies such nodes.

**Answer, in short**

- Neighbors chosen by L2 distance between the circuit input angles (angle kNN) beat AS on
  7 of 8 graphs in all 5 seeds, at any homophily level. They reach AS accuracy with
  **42-68% fewer shots**. The eighth graph, Actor, has almost no room to improve
  (analytic − AS = 0.07%p).
- Graph neighbors also beat AS on the homophilous graphs (Cora, CiteSeer). With the GCN
  encoder they give the highest accuracy there. On heterophilous graphs they are worse
  than AS: they can need up to 3.4x the AS shots to reach AS accuracy.
- Choosing graph vs kNN per seed on validation picks graph neighbors on Cora / CiteSeer
  and kNN everywhere else (mean +0.35%p vs AS at matched budgets).

All quantum computation is ideal simulation (PennyLane `default.qubit`). Training uses exact
expectations. Inference draws multinomial shot counts from the exact measurement
distribution. Device noise and readout errors are not modeled, the same scope as the
source paper.

## Method

### Model

```
node features + graph
  -> 2-layer GNN encoder (GCN or GraphSAGE, hidden 64)
  -> angles theta_i = pi * tanh(encoder output)        (one per qubit, in (-pi, pi))
  -> VQC: RY(theta_i) on qubit i, then 2 x (Rot on every qubit -> CNOT chain)
  -> readout: <Z_i> on C wires (C <= qubits), or the basis distribution of the last
     ceil(log2 C) wires (Roman-empire, 18 classes)
  -> classical head (Linear -> GELU -> Linear) -> class probabilities
```

Encoder, circuit and head are trained end to end on exact expectations (full batch,
5 seeds). The checkpoint is selected on validation accuracy; the test split is never
used for selection. Code: `src/models.py`, adapted from the source repository's
`src/qnn_model.py` (graph encoders, multiclass readout).

### Finite-shot inference and cost

- Every non-training node (the measurement pool) is measured in stages of
  128 -> 256 -> 512 -> 1024 cumulative shots.
- After each stage, every node that is still measuring decides whether to stop.
- **Cost** is the mean number of shots per pool node.
- **Analytic accuracy** (infinitely many shots) is the upper bound of every policy.
- Within one repetition all policies share the same shot outcomes (common random
  numbers), so differences between policies come only from how shots are allocated.

### Baseline: AS (multiclass port of the source repository's rule)

- Stop node i when `m_i > delta_k(q)`.
- `m_i` is the node's own top-1 minus top-2 estimated probability.
- `delta_k(q)` is the q-quantile of the stage-k estimation error `2 max_c |p_hat_c - p_c|`
  on validation nodes. The quantile q is the budget knob.
- Code: `calibration_errors` / `deltas_for` in `src/shot_sim.py` (delta) and the `as` rule
  in `src/policies.py` (stopping).

### Proposed: neighbor evidence rule

```
stop node i when   m_i + lambda * s_i > delta_k(q)          (lambda = 2)
Q_i = mean of the current estimates p_hat_j of i's measured neighbors j   (unweighted)
s_i = Q_i[top_i] - max_{c != top_i} Q_i[c]                 (in [-1, 1]; 0 without neighbors)
```

- Neighbors that agree with the node's current top class let it stop earlier.
  Neighbors that disagree make it measure longer.
- Neighbors that already stopped contribute their final estimate.
- The prediction is still the node's **own** estimate: neighbors only change when it
  stops, never its answer.
- `lambda = 0` is AS.

Two neighbor sets, otherwise identical:

- **Angle kNN** (`evidence|uni|lam=2+l2knn10`): the 10 nearest nodes by L2 distance between
  the angle vectors theta. The angles come from the classical encoder, so they are
  available before any measurement. Why this works: each qubit gets one RY on |0>
  (no re-uploading) and the ansatz U is shared, so for the measurement distributions
  ```
  TV(p_theta, p_theta') <= sqrt(1 - prod_j cos^2(dtheta_j / 2)) <= 1/2 ||theta - theta'||_2
  ```
  Nodes with close angles therefore have close outputs, independent of labels or
  homophily, and their shots act like extra samples of the node's own distribution.
- **Graph neighbors** (`evidence|uni|lam=2`): the 1-hop neighbors in the input graph.

Code: `src/policies.py`.
- `knn_edges`, `NeighborGraph.edges`: neighbor sets.
- `mix`: Q.
- `evidence`: s.
- `stop_decision`, `run_policy`: the staged loop.

`src/policies_torch.py` is a batched GPU engine that makes the same decisions.

## Datasets and models

| Graph | Edge homophily | Nodes / classes | Encoder | Qubits / readout | Analytic acc. | AS (q=0.95) acc. / shots |
|---|---|---|---|---|---|---|
| Cora | 0.81 | 2,708 / 7 | GCN | 8 / <Z> | 79.64 | 79.07 / 383 |
| CiteSeer | 0.74 | 3,327 / 6 | GCN | 8 / <Z> | 66.80 | 65.94 / 568 |
| Cora-sh50 (synthetic) | 0.41 | 2,708 / 7 | SAGE | 8 / <Z> | 50.98 | 50.40 / 736 |
| Chameleon | 0.23 | 2,277 / 5 | SAGE | 8 / <Z> | 67.28 | 66.50 / 602 |
| Actor | 0.22 | 7,600 / 5 | SAGE | 8 / <Z> | 34.53 | 34.46 / 843 |
| Cora-rw100 (synthetic) | 0.16 | 2,708 / 7 | SAGE | 8 / <Z> | 34.50 | 34.06 / 849 |
| Roman-empire | 0.05 | 22,662 / 18 | SAGE | 10 / basis (5 wires) | 73.33 | 72.85 / 460 |
| Cora-sh100 (synthetic) | 0.00 | 2,708 / 7 | SAGE | 8 / <Z> | 75.14 | 74.33 / 524 |

- **Cora-shP**: P% of Cora's edges rewired to connect class c with class c±1. Neighbors
  disagree with the node but still identify its class.
- **Cora-rw100**: all edges rewired at random with degrees kept, so the graph carries
  no information.
- **Splits**: Planetoid public split for Cora / CiteSeer and their variants. For the
  others, seed s uses official split s.
- **Encoders**: GCN for the two homophilous benchmarks, GraphSAGE (own features kept
  apart from the neighbor mean) for the heterophilous ones. The encoder control below
  runs SAGE on Cora / CiteSeer too.
- **Fixed settings**: lambda = 2 and k = 10 were fixed on validation before the final
  runs. Roman-empire was added afterwards and is held out for that choice.

## Results

**Protocol.**
- Budgets: the AS budgets at q in {0.7, 0.8, 0.9, 0.95, 0.99, 0.999}. Each policy's
  (shots, accuracy) curve is interpolated to these budgets.
- Δacc: test accuracy minus AS at the same budget, averaged over budgets and seeds (%p).
- Δfid: the same for fidelity, the share of nodes whose prediction equals the analytic
  prediction.
- Shot saving: how many fewer shots than AS are needed to reach AS accuracy.
- (k): number of seeds, out of 5, with Δacc > 0.
- Size: 5 seeds x 20 measurement repetitions.

### Main comparison (`artifacts/planb/*/neighbor_study/main/report_test.csv`)

| Graph (homophily) | Graph nbrs Δacc (k) | Δfid | Shot saving | Angle kNN Δacc (k) | Δfid | Shot saving |
|---|---|---|---|---|---|---|
| Cora (0.81) | **+0.48 (5)** | +0.46 | 44.6% | +0.33 (5) | **+0.71** | **49.5%** |
| CiteSeer (0.74) | **+0.32 (5)** | +0.48 | 56.9% | +0.24 (5) | **+0.57** | **63.3%** |
| Cora-sh50 (0.41) | −0.02 (3)* | −0.86 | −0.8% | **+0.45 (5)** | **+1.60** | **63.9%** |
| Chameleon (0.23) | −0.64 (0)* | −1.74 | −72.2% | **+0.52 (5)** | **+1.61** | **50.0%** |
| Actor (0.22) | −0.00 (3) | −0.50 | 12.9% | +0.00 (2) | +0.12 | 66.6%† |
| Cora-rw100 (0.16) | −0.20 (0)* | −1.64 | −7.2% | **+0.17 (5)** | **+0.99** | **67.8%** |
| Roman-empire (0.05) | −0.53 (0)* | −1.34 | −114.1% | **+0.20 (5)** | **+0.59** | **42.3%** |
| Cora-sh100 (0.00) | −0.49 (0)* | −0.97 | −236.6% | **+0.72 (5)** | **+1.31** | **50.9%** |

- \* The policy never spends as little as the lowest budgets, so its Δacc averages only
  the higher budgets and looks less bad than it is. Shot saving is the reliable column.
- † Actor: policies differ by about 0.01%p in accuracy, so the saving carries little meaning.
- On the same metric, AS against itself shows 2-11% (Actor 24%). This comes from
  monotonizing flat parts of the accuracy curve; read it as the floor.

**Reading.**
- On homophilous graphs both neighbor sets roughly halve the shots. Graph neighbors
  gain more accuracy; kNN gains more fidelity and saves more shots.
- Graph neighbors' extra accuracy comes from a label-homophily prior: stopping is biased
  toward the neighbors' answer, which is usually the true class there. It is not shot
  sharing, and on heterophilous graphs it turns into disagreement that keeps nodes
  measuring.
- Angle kNN wins regardless of graph structure.

**Validation selection.** Per seed, pick graph vs kNN by validation Δacc:
- Picks: graph on Cora 5/5 and CiteSeer 4/5, kNN 5/5 on every other graph.
- Test Δacc averaged over the 8 graphs: +0.35%p, vs +0.33 for always-kNN and −0.13 for
  always-graph.

### Controls

Each control has its own policy list in `config/policies/`.

- **kNN space** (`l2abl`): same rule with kNN in different spaces.
  - Only the measured model's own angles raise fidelity, on 8/8 graphs.
  - Raw features, the angles of a separately trained graph-free MLP + VQC, and random
    neighbors all lower fidelity on 8/8.
  - Random neighbors also lower accuracy on 8/8. The gain therefore comes from choosing
    similar neighbors, not from having more of them.
- **kNN distance** (`knnmetric`): cosine / L2 / L1 on the angles give the same results.
  Mean Δacc is +0.32 / +0.33 / +0.32. L2 is used because the bound above is stated in L2.
- **Neighbor weights** (`uniw`, `l2abl`): GCN-normalized weights on graph neighbors and
  RBF weights on kNN neighbors are never better than the plain mean.
  - For graph neighbors, the weights do move s at many nodes. But whether a neighbor
    agrees with the node does not depend on the neighbor's degree (agreement rates
    differ by 1-4%p across degree terciles), so the weights add noise and no signal.
- **lambda** (`lamsweep`): for kNN, lambda in {0.5, 1, 2, 3, 5} gives mean Δacc
  +0.24 / +0.31 / +0.33 / +0.31 / +0.30. Shot saving is 46 / 55 / 57 / 56 / 52%.
  - The 7 graphs other than Actor beat AS in 5/5 seeds at every lambda.
  - Graph neighbors on heterophilous graphs get worse as lambda grows (Chameleon
    saving −15% -> −95%), so lowering lambda does not rescue them.
- **Encoder** (`sagehomo`): with GraphSAGE on Cora / CiteSeer, the overall picture is
  unchanged: graph neighbors win only on homophilous graphs, kNN wins regardless of
  the graph.
  - On SAGE Cora, kNN beats graph neighbors on every metric: Δacc +0.43 vs +0.31,
    Δfid +0.99 vs +0.07, saving 43.5% vs 28.3%.
  - On SAGE CiteSeer, graph neighbors keep the accuracy lead (+0.65 vs +0.53), and kNN
    saves more shots (61.6% vs 46.4%).
  - So the extra accuracy of graph neighbors over kNN on homophilous graphs depends on
    GCN smoothing, which makes linked nodes' outputs alike.
- **Class compatibility** (`compat`, code only, results not shipped): models heterophily
  directly instead of choosing similar neighbors.
  - Estimate H[c, c'] (how often a node of class c has a neighbor predicted c') on
    train + validation nodes.
  - Fuse the node's own estimate with its graph neighbors through H.
  - Stop on the fused margin (`compat_own|uni|lam=0.5+sum`).
  - In an earlier run it beat AS on the class-shifted Cora-sh100 / sh50 (Δacc +1.19 /
    +0.63, fidelity gains only +0.20 / +0.26). It was about 0 on Chameleon, Actor,
    Roman-empire and Cora-rw100, where neighbor labels carry little class signal.
  - Run it with `./run_experiments.sh compat`.

### Scope

- **Ideal simulation**: no device noise.
- **Small accuracy gains**: the gap between analytic and AS accuracy is 0.5-0.9%p, so
  the main effect is shot saving.
- **Synchronous measurement**: all pool nodes are measured stage by stage together.
- **kNN cost**: the angle-kNN search is classical and is not counted in the shot cost.

## Reproduce

```bash
conda create -n qiskit python=3.13 && conda activate qiskit   # tested: Python 3.13.7
pip install -r requirements.txt
```

Datasets are downloaded to `data/` on first use. The synthetic Cora variants are built
from Cora when loaded.

```bash
./run_train.sh                 # trains missing checkpoints (all are shipped, so this is a no-op)
./run_experiments.sh           # all policy lists; or e.g. ./run_experiments.sh main lamsweep
```

- Both scripts honor `PYTHON`, `JOBS` (parallel processes, default 3) and
  `GQNN_THREADS` (threads per process, default 1).
- Select the GPU with `CUDA_VISIBLE_DEVICES`. Training and the batched policy engine
  use CUDA when available.
- With the shipped checkpoints, `run_experiments.sh` reproduces the shipped results row
  for row (common random numbers are seeded per dataset, seed and repetition).

Single steps:

```bash
python -m src.train --config config/planb_sage.yaml --dataset chameleon --encoder sage --seed 0
python -m src.neighbor_study run --config config/planb_sage.yaml --tag main --dataset chameleon --seed 0
python -m src.neighbor_study analyze --config config/planb_sage.yaml --tag main
```

`run` simulates one (dataset, seed) with the policy list `config/policies/<tag>.json`
(override with `--policies`). `run_experiments.sh` loops it over all datasets and seeds.

`analyze` writes the following to `artifacts/planb/<gcn|sage|roman>/neighbor_study/<tag>/`:
- `report_test.csv`: per policy Δacc, seeds positive, Δfid, shot saving (mean and worst
  seed), and the share of the analytic − AS gap closed.
- `gains_{val,test}.csv`: per-budget gains, used for the validation selection.
- `shots_to_match_test.csv`: shots needed to reach AS accuracy at each AS operating point.

Policy names read `rule|weights[|lam=<lambda>][+sum][+<neighbor set>][+rewired]`.
- rule: `as`, `evidence`, `compat_own`; weights: `uni`, `gcn` (graph), `rbf` (kNN).
- `+sum` (compat only) sums the neighbor log-likelihoods instead of averaging them.
- The neighbor set is the graph (no suffix) or `<space><metric>knn<k>`:
  - space: none = circuit angles, `f` = raw features, `m` = MLP + VQC angles.
  - metric: none = cosine, `l2`, `l1`.
- `+rewired` replaces neighbors by random nodes.

## Repository layout

```
config/planb_gcn.yaml          GCN + VQC, Cora / CiteSeer           -> artifacts/models/
config/planb_sage.yaml         GraphSAGE + VQC, other graphs         -> artifacts/planb/sage/models/
config/planb_roman.yaml        GraphSAGE + 10-qubit VQC, Roman-empire -> artifacts/planb/roman/models/
config/planb_mlp_*.yaml        graph-free MLP + VQC (kNN-space control) -> artifacts/planb/mlp/*/models/
config/policies/<tag>.json     policy list of each experiment
src/models.py                  encoders, VQC, readout, head
src/train.py                   training (validation checkpoint selection)
src/shot_sim.py                exact measurement distributions, shot sampling, AS thresholds
src/policies.py                neighbor sets, AS / evidence / compat rules, staged stopping loop (numpy)
src/policies_torch.py          batched GPU engine with identical decisions
src/neighbor_study.py          experiment runner and matched-budget analysis
src/graph_stats.py             homophily and neighbor statistics
run_train.sh, run_experiments.sh
```

## Source

The model structure, analytic training, finite-shot evaluation protocol and the AS rule
follow [AdaptiveShot_HybridQAD_Framework](https://github.com/msudipto/AdaptiveShot_HybridQAD_Framework)
(arXiv:2610.05835). This repository re-implements them for multiclass node
classification with graph encoders and does not import the source code. To run the
source repository itself with PennyLane 0.45.1, replace `qml.DeviceError` with
`qml.exceptions.DeviceError` in its `src/qnn_model.py`.
