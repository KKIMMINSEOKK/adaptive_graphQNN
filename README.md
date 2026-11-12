# GraphQNN Baseline: GCN + Quantum Classifier on Cora / CiteSeer

Neighbor-aware adaptive-shot inference for graph node classification with a
variational quantum classifier (VQC). The model and evaluation protocol follow
[AdaptiveShot_HybridQAD_Framework](https://github.com/msudipto/AdaptiveShot_HybridQAD_Framework)
(arXiv:2610.05835): hybrid embedder -> VQC -> classical head, analytic training,
finite-shot evaluation of the frozen checkpoint.

**Question.** With one trained GCN + VQC model, can the measurement-allocation
policy use the graph (the neighbors' finite-shot results) to spend fewer shots
than the repository's adaptive-shot rule (AS), which only looks at each node's
own measurements?

All quantum computation is ideal simulation (PennyLane `default.qubit`): training
uses exact expectations, inference draws multinomial shot counts from the exact
measurement distribution. Device noise, readout errors and execution cost are not
modeled; the same scope as the source paper.

## Setup

```bash
conda create -n qiskit python=3.13 && conda activate qiskit   # tested: Python 3.13.7
pip install -r requirements.txt
```

Datasets are downloaded on first use: Cora/CiteSeer (Planetoid public split) to
`data/planetoid/` (`config/baseline.yaml`), Actor and Amazon-ratings (10 official
50/25/25 splits; seed s uses split s) to `data/graphs/` (`config/heterophily.yaml`).

**Compute.** Each process uses `GQNN_THREADS` torch/BLAS threads (default 1);
the run scripts default to 3 CPU threads in total. Training runs on `model.device`
(`auto`: cuda if available; the committed Cora/CiteSeer checkpoints were trained
on CPU, the heterophilous ones on GPU). Policy simulation uses
`neighbor_study.engine: torch` (batched, GPU when available, `device: auto`);
`engine: numpy` is the original CPU implementation and gives the same rows.
Select the GPU with `CUDA_VISIBLE_DEVICES`.

## Model

```
node features + graph
  -> 2-layer GCN -> 8 angles = tanh(.) * pi
  -> VQC: RY encoding + 2 x (Rot on every wire, CNOT chain), 8 qubits
  -> <Z_i> on wires 0..C-1  (Cora C=7, CiteSeer C=6)
  -> MLP head (C -> 32 -> C) -> log_softmax
```

Full-batch training on the Planetoid public split (Cora 140/500/1000, CiteSeer
120/500/1000), 5 seeds. Validation accuracy selects the checkpoint; the test
split is never used for selection. Hyperparameters (validation-selected, 3
seeds): lr 0.05, dropout 0.8, no gradient clipping, 500 epochs without early
stopping, weight decay 5e-4 on the GCN only. `default.qubit` + backprop
simulates each node batch as one broadcasted statevector (30-100x faster than
`lightning.qubit` + adjoint at 8 qubits).

## Protocols

**Fixed-shot** (`src/finite_shots.py`): the exact joint Z-basis distribution of
the readout wires (2^C outcomes) is computed and checked against the analytic
probabilities; counts are drawn at 128/256/512/1024 shots, `<Z_i>` is
re-estimated and passed to the trained head.

**Repository-style adaptive shots** (`src/adaptive_shots.py`): multiclass port
of the repository rule. Nodes are measured in cumulative stages 128 -> 256 ->
512 -> 1024 and stop once their top-1/top-2 margin exceeds delta_k(q), the
q-quantile of 2 * max_c |p_hat_c - p_c| on validation nodes (for C = 2 this is
the repository rule). Policies: Fixed-s, AS-VQC-90/95/99, and a budget-shuffled
control with the AS-95 shot histogram randomly reassigned across nodes.

**Neighbor-aware policies** (`src/policies.py`, `src/neighbor_study.py`):

* Synchronous rounds: all non-training nodes are measured stage by stage; after
  each stage every active node decides from its own estimate and its
  neighbors' current estimates. Cost = average shots over all measured nodes,
  neighbors included.
* All policies share the same measurement outcomes per repetition
  (`src/shot_sim.py`), so differences come from allocation alone.
* Each policy's budget knob q is swept; policies are compared at the budgets
  AS uses at q = 0.7 ... 0.999.
* Screening (seeds 0-1, 4 reps, ~1000 configurations) selects on validation
  nodes; confirmation uses fresh randomness, all 5 seeds, 20 reps, test nodes.
* Controls: structure-only rule (degree), post-hoc neighbor fusion after AS
  (for rules that fuse predictions), and randomly rewired neighbors (each node
  keeps its neighbor count; homophily check).

Policy families (stopping rules; m = own top-1/top-2 margin, delta = calibrated
margin at the current stage):

| Family | Rule |
|---|---|
| `as` | m > delta (repository) |
| `degree` | delta scaled by node degree (structure only) |
| `evidence` | m + lam * s > delta, s = neighbor-mixture margin of own top class vs best rival |
| `agree_scale` | m > delta * exp(-alpha (2a - 1)), a = weighted share of neighbors agreeing with own top class |
| `agree_gate` | m > delta, or m > beta * delta when a >= tau |
| `agree_strict` | stricter threshold when neighbors disagree |
| `fuse_own` | decide on (1 - lam) p_i + lam Q_i (must keep own top class); predict with own estimate |
| `fuse` (lin / poe) | decide and predict with the neighbor-fused estimate |

Neighbor weights: uniform, GCN normalization, input-feature or angle cosine
similarity, optionally times neighbor confidence, shots so far, or prediction
similarity; optional 2-hop neighbors and training-node labels.

## Results

Test accuracy, mean over 5 seeds (repetitions averaged within seed first).

### 1. Baseline and repository-style adaptive shots

| | Cora acc (%) | Cora avg shots | CiteSeer acc (%) | CiteSeer avg shots |
|---|---|---|---|---|
| Analytic (infinite shots) | 79.6 ± 0.8 | - | 66.8 ± 1.3 | - |
| Fixed-128 | 75.5 | 128 | 61.6 | 128 |
| Fixed-256 | 77.6 | 256 | 64.2 | 256 |
| Fixed-512 | 78.7 | 512 | 65.5 | 512 |
| Fixed-1024 | 79.2 | 1024 | 66.1 | 1024 |
| AS-VQC-90 | 79.1 | 339 | 66.1 | 502 |
| AS-VQC-95 | 79.2 | 387 | 66.1 | 566 |
| Budget-shuffled AS-95 | 77.0 | 387 | 64.4 | 566 |

AS-95 matches Fixed-1024 with 38% (Cora) / 55% (CiteSeer) of the shots; the
budget-shuffled control loses ~2%p, so the allocation itself matters.

### 2. Neighbor-aware policies vs AS (confirmation run)

Accuracy gain over AS at matched budgets (%p, averaged over the 6 AS budgets;
SD over seeds). Net shot saving = share of AS's budget saved while matching AS
accuracy, minus AS's own value under the same procedure (3-5%). Prediction is
the node's own estimate for all rows except the last two.

| Policy | Cora gain | CiteSeer gain | Seeds > 0 | Net shot saving (Cora / CiteSeer) | Rewired-neighbor gain |
|---|---|---|---|---|---|
| evidence (GCN weights, lam=2) | +0.48 ± 0.18 | +0.32 ± 0.20 | 5/5, 5/5 | 42% / 52% | -0.57 / -0.79 |
| fuse_own (pred. similarity, lam=0.8) | +0.48 ± 0.19 | +0.34 ± 0.22 | 5/5, 5/5 | 41% / 51% | -0.95 / -0.94 |
| agree_scale (confidence, alpha=2) | +0.35 ± 0.18 | +0.22 ± 0.16 | 5/5, 5/5 | 43% / 49% | -0.50 / -0.88 |
| agree_gate (beta=0.1, tau=0.75) | +0.31 ± 0.14 | +0.24 ± 0.17 | 5/5, 5/5 | 34% / 45% | -0.09 / -0.32 |
| fuse lin (GCN weights, lam=0.5) | +1.91 ± 0.47 | +1.15 ± 0.50 | 5/5, 5/5 | - | -11.6 / -12.5 |
| AS + post-hoc fusion (same fusion) | +1.59 ± 0.41 | +0.95 ± 0.33 | 5/5, 5/5 | - | - |

* Gains hold on every seed, with higher agreement with the analytic decision as
  well, and turn negative with randomly rewired neighbors: they come from the
  real graph (homophily), not from the shape of the rule. The degree-only
  control gives no gain and was dropped after screening, as was agree_strict.
* At low budgets the effect is largest: evidence reaches 79.6% on Cora at
  ~200 average shots (AS 77.7%, Fixed-1024 79.1%) and 66.3% on CiteSeer at ~300
  (AS 65.0%, Fixed-1024 66.0%), same measurement streams.
* Training-node labels, weight variants and 2-hop neighbors change little.
* Fusing neighbor predictions gives the largest accuracy, but most of it is
  post-hoc smoothing (AS + the same fusion); neighbor-aware stopping adds
  +0.2-0.3%p on top.

Full table: `artifacts/neighbor_study/final/report_test.csv`.

**Interpretation caveat.** evidence stops a node early when its neighbors
support its current top class and keeps measuring while they disagree, until
its own estimate agrees with them or reaches 1024 shots. Part of the accuracy
gain is therefore a bias toward neighbor-consistent answers through optional
stopping, not only shot savings. Heterophilous nodes pay for it: they use the
most shots and can stop on a neighbor-supported class after a noisy round.
Shot savings are large partly because the AS accuracy curve is flat near its
plateau; read them together with the accuracy-vs-shots curves
(`python -m src.plot_neighbor_study`).

### 3. Readout variants

`model.readout: zexp` (default) measures `<Z_i>` on C wires (2^C outcomes).
`model.readout: basis` maps class c to basis state |c> of the last
ceil(log2 C) wires (3 wires, 8 outcomes), either through the MLP head
(`config/readout_basis_head.yaml`) or directly as P(|c>) renormalized over the C
valid states (`config/readout_basis_direct.yaml`).

Basis readout is worse at every shot budget (same hyperparameters, which were
also the best for basis in a validation sweep). Analytic test accuracy Cora 76.4
/ 72.2 (head / direct) vs 79.6, CiteSeer 64.1 / 63.4 vs 66.8; zexp at 128 shots
already matches basis+head at 1024 on Cora, and AS saves no more shots with the
smaller outcome space.

### 4. Heterophilous graphs (Actor, Amazon-ratings)

`config/heterophily.yaml`: same model and protocol; validation-selected
per-dataset training (Actor lr 0.05, dropout 0.5, 200 epochs; Amazon-ratings lr
0.01, dropout 0.5, 400 epochs), compact screening grid (~220 configurations,
seeds 0-1), every policy family carried to confirmation (5 seeds, 20 reps).

Graph statistics (test nodes, mean over seeds; "own vs neighbors" = analytic
prediction equals the argmax of the measured neighbors' mean prediction):

| | Adjusted homophily | Neighbor predictions agree | Own vs neighbors | Analytic acc | Mean margin |
|---|---|---|---|---|---|
| Cora | 0.77 | 84% | 90% | 79.6% | 0.62 |
| CiteSeer | 0.67 | 88% | 91% | 66.8% | 0.46 |
| Amazon-ratings | 0.14 | 81% | 85% | 46.3% | 0.18 |
| Actor | 0.01 | 57% | 65% | 29.1% | 0.10 |

Shot behaviour: Amazon-ratings is shot-starved (Fixed-128 37.5%, Fixed-1024
43.9%; 22% of decisions still differ from analytic at 1024 shots) and AS saves
little (AS-95 uses 975 shots on average). On Actor accuracy hardly depends on
shots (Fixed-128 28.6%, Fixed-1024 28.9%).

Accuracy gain over AS at matched budgets (%p, own-prediction rules, seeds > 0):

| Policy | Amazon-ratings | Actor |
|---|---|---|
| evidence | +0.12 (5/5); with training labels +0.18 (5/5) | -0.01 (2/5) |
| fuse_own | +0.12 (5/5); with labels +0.18 (5/5) | -0.01 (2/5); with labels +0.05 (3/5) |
| agree_scale | +0.08 (5/5); with labels +0.15 (5/5) | -0.04 (2/5) |
| rewired-neighbor controls | -0.09 to -0.24 | about 0 |

* Amazon-ratings: small but consistent gains that vanish with rewired
  neighbors. evidence peaks at 44.1% with ~740 average shots and the label
  variant of fuse_own at 44.4% with ~580, above AS / Fixed-1024 (44.0% / 43.9%).
  Label homophily is weak, but neighbor predictions still agree (81%); the
  controlled experiments in section 5 show that GCN smoothing alone does not
  explain this (rewired Cora at similar homophily gives no gain).
* Actor: no gain; signs vary across seeds. 45% of test nodes have no measured
  neighbor (all neighbors are training nodes), and shots barely change accuracy.
  Its shot-saving numbers are noise (the AS curve is flat) and are not reported.
* Fusion: Amazon-ratings +0.6 to +1.1%p, mostly post-hoc smoothing
  (+0.06 to +0.12%p from neighbor-aware stopping); Actor -0.02 to -1.1%p.

Overall the gain of neighbor-aware stopping orders with neighbor informativeness:
Cora > CiteSeer > Amazon-ratings > Actor. Full table:
`artifacts/heterophily/neighbor_study/final/report_test.csv`; statistics:
`artifacts/heterophily/summary/graph_stats.csv`.

### 5. Controlled homophily (robustness)

`run_robustness.sh`, prespecified policy sets (no new screening), 5 seeds x 20
reps. Gains are for evidence (GCN weights, lam=2) over AS at matched budgets, %p
(seeds > 0); figure: `artifacts/robustness/figures/evidence_vs_homophily.png`.

**Graph rewired, model retrained** (`config/robustness_cora_rewire.yaml`, Cora
with 25-100% of edges rewired keeping degrees; MLP column:
`config/robustness_cora_mlp.yaml`, one MLP encoder model, only the policies'
neighbor graph changes):

| Graph | Adjusted homophily | GCN analytic acc | GCN gain | MLP gain |
|---|---|---|---|---|
| Cora | 0.77 | 79.6% | +0.48 (5/5) | +0.17 (5/5) |
| 25% rewired | 0.58 | 63.8% | +0.22 (5/5) | +0.15 (5/5) |
| 50% rewired | 0.38 | 49.4% | +0.10 (3/5) | +0.08 (4/5) |
| 75% rewired | 0.18 | 37.8% | -0.01 (1/5) | +0.04 (4/5) |
| 100% rewired | 0.00 | 30.6% | +0.11 (5/5)* | +0.03 (3/5) |

\* Degenerate: the GCN collapses to near-majority-class predictions, so
neighbor predictions agree without carrying information.

**Policy neighbors rewired, model unchanged** (`config/robustness_policy_rewire.yaml`):

| Rewired neighbor slots | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Cora | +0.48 | +0.25 | -0.08 | -0.54 | -0.57 |
| CiteSeer | +0.32 | +0.14 | -0.08 | -0.33 | -0.79 |

* The gain shrinks with graph homophily and is gone at an adjusted homophily of
  about 0.2.
* GCN smoothing amplifies the gain when neighbors are informative (Cora +0.48
  vs +0.17 with an MLP encoder) but does not extend it to weak homophily: below
  about 0.4 GCN and MLP gains are the same.
* Amazon-ratings (+0.12 at 0.14) lies above the rewired-Cora trend, so real
  heterophilous graphs can keep usable neighbor structure that label homophily
  does not capture.
* When the model and the policy use the same graph, none of the four main
  policies (evidence, fuse_own, agree_scale, agree_gate) lost more than 0.03%p
  with the GCN encoder (with GraphSAGE they can, see section 6). It hurts (down
  to -0.8%p) when the policy's neighbor information is corrupted relative to the
  graph the model was trained on, crossing zero at about 50% random neighbors.

Caveats: one rewired graph per level, 5 seeds (SD about 0.2%p at 50%); the MLP
model has very low margins (mean top-1/top-2 gap 0.03), so its shot noise differs
from the GCN's.

### 6. Heterophily-robust encoder (GraphSAGE)

`run_fair_encoder.sh` (`config/fair_sage_cora.yaml`, `config/fair_sage_actor.yaml`):
GraphSAGE encoder (own features kept apart from the neighbor mean) in place of the
GCN, retrained on Cora, 75%/100% rewired Cora and Actor; same prespecified policy
sets as the GCN runs, 5 seeds x 20 reps. Columns at the AS-95 operating point
(same simulation): accuracy of evidence (lam=2; GCN weights on Cora graphs,
uniform on Actor) at the AS-95 budget, and the shots evidence needs to reach the
AS-95 accuracy.

| Graph | Adj. homophily | Encoder | Analytic | Fixed-1024 | AS-95 acc / shots | Evidence acc at AS-95 budget | Evidence shots to AS-95 acc |
|---|---|---|---|---|---|---|---|
| Cora | 0.77 | GCN | 79.6 | 79.2 | 79.07 / 383 | 79.30 (+0.24, 5/5) | 193 (-50%) |
| Cora | 0.77 | SAGE | 76.7 | 76.3 | 76.31 / 410 | 76.63 (+0.32, 5/5) | 200 (-51%) |
| 75% rewired | 0.18 | GCN | 37.8 | 36.8 | 36.82 / 864 | 36.79 (-0.02, 1/5) | 817 (-5%) |
| 75% rewired | 0.18 | SAGE | 38.3 | 37.3 | 37.40 / 860 | 37.51 (+0.11, 4/5) | 632 (-26%) |
| 100% rewired | -0.01 | GCN | 30.6 | 29.6 | 29.82 / 960 | 29.88 (+0.06, 5/5)* | 488 (-49%)* |
| 100% rewired | -0.01 | SAGE | 34.5 | 34.1 | 34.06 / 849 | 33.98 (-0.08, 3/5) | 834 (-2%) |
| Actor | 0.00 | GCN | 29.1 | 28.9 | 28.90 / 744 | 28.89 (-0.01, 2/5) | n/a** |
| Actor | 0.00 | SAGE | 34.5 | 34.5 | 34.51 / 843 | 34.51 (-0.00, 3/5) | n/a** |

\* Degenerate GCN (near-majority predictions). \*\* Accuracy is flat in the shot
count (Fixed-128 within 0.3%p of analytic), so shots-to-match is noise.

Mean gain over AS across matched budgets (%p, seeds > 0):

| Graph | evidence GCN | evidence SAGE | best label-free policy, SAGE | best policy incl. train labels, SAGE |
|---|---|---|---|---|
| Cora | +0.48 (5) | +0.31 (5) | +0.48 (5), evidence 2-hop | +0.44 (5) |
| 75% rewired | -0.01 (1) | +0.05 (3) | +0.05 | +0.13 (5), fidelity -1.4 |
| 100% rewired | +0.11 (5)* | -0.19 (1) | -0.03 (2) | -0.03 (2) |
| Actor | -0.01 (2) | -0.00 (3) | about 0 | +0.07 (4), fidelity -1.5 |

* SAGE raises heterophilous accuracy by 4-5%p and does not collapse on the random
  graph, but AS still needs about 850 shots per node there.
* Neighbor-prediction agreement drops without GCN smoothing (Cora 84 -> 80%,
  75% rewired 47 -> 31%, 100% rewired 64 -> 25%, Actor 57 -> 28%).
* With homophily the gain does not depend on GCN smoothing: about half the
  shots of AS at equal accuracy with either encoder.
* Without homophily, evidence can now hurt (100% rewired: -0.19%p, 4/5 seeds
  negative); the "same graph never hurts" observation of section 5 was partly a
  GCN-smoothing effect. A deployable version needs a safeguard, e.g. lam=0 among
  the validation candidates.
* Gains under weak homophily come from train-label variants that change the
  model's decisions (fidelity drops), not from better shot allocation.

**Reading accuracy gains.** No stopping policy can exceed the analytic accuracy;
it can only recover nodes lost to shot noise. At AS-95 that headroom is about
0.5%p on Cora (79.07 vs 79.6), of which evidence recovers 45%; at the AS q=0.7
budget (237 shots) it recovers 1.25 of 1.34%p (93%). The primary effect is
therefore shot saving at equal accuracy, not higher accuracy.

### Reference points and scope

* A plain 2-layer GCN (hidden 16, no quantum bottleneck) reaches about 82%
  (Cora) / 71% (CiteSeer) in this pipeline with no shots; a classical layer of
  the same shape in place of the VQC performed on par with it in early tuning.
  The study is about measurement cost given a VQC, not quantum advantage.
* Synchronous rounds assume batch (transductive) inference and need up to 4
  measure-decide round trips instead of 1.

## Usage

```bash
./run_baseline.sh         # train -> fixed-shot -> repository AS -> aggregate
./run_neighbor_study.sh   # screening -> selection -> confirmation (needs trained models)
python -m src.plot_neighbor_study   # accuracy-vs-shots and shot-saving figure

# individual steps
python -m src.train --config config/baseline.yaml --all
python -m src.finite_shots --config config/baseline.yaml --all
python -m src.adaptive_shots --config config/baseline.yaml --all
python -m src.aggregate --config config/baseline.yaml
python -m src.neighbor_study {run,select,analyze} --phase {screen,final} [--dataset cora --seed 0]

# heterophilous graphs (GPU training and policy simulation)
CUDA_VISIBLE_DEVICES=0 ./run_baseline.sh config/heterophily.yaml
CUDA_VISIBLE_DEVICES=0 ./run_neighbor_study.sh config/heterophily.yaml

# controlled-homophily robustness experiments (section 5; needs the Cora/CiteSeer models)
CUDA_VISIBLE_DEVICES=0 ./run_robustness.sh

# GraphSAGE encoder (section 6; reuses the policy sets selected for Cora/heterophily)
CUDA_VISIBLE_DEVICES=0 ./run_fair_encoder.sh
```

`run_baseline.sh` uses one process with 3 threads, `run_neighbor_study.sh` 3
processes with 1 thread each (`JOBS`, `GQNN_THREADS` override).

Add `--config config/readout_basis_head.yaml` (or `_direct`) for the readout
variants; their outputs go to `artifacts/readout_basis_*`. Optional controls
(add to `runs` in the config): `encoders: [gcn, mlp]` for a no-graph encoder,
`classifiers: [quantum, classical]` for a classical readout with the same
bounded output.

To run the source repository with PennyLane 0.45.1, replace `qml.DeviceError`
with `qml.exceptions.DeviceError` in its `src/qnn_model.py`.

## Code

| File | Role |
|---|---|
| `src/common.py` | config (incl. per-dataset model overrides), dataset loading and splits, thread limit, output paths, job list |
| `src/models.py` | GCN/GraphSAGE/MLP encoder, VQC readout (zexp / basis), head |
| `src/train.py` | analytic training, checkpoint selection |
| `src/finite_shots.py` | exact readout distribution, fixed-shot evaluation |
| `src/shot_sim.py` | shared stage-wise shot simulation and validation calibration |
| `src/policies.py` | all stopping / fusion policies and neighbor weighting (numpy engine) |
| `src/policies_torch.py` | the same policies, batched over budget knobs and repetitions (torch / GPU engine) |
| `src/adaptive_shots.py` | repository-style AS evaluation |
| `src/neighbor_study.py` | policy grid, screening, selection, matched-budget analysis, report |
| `src/aggregate.py` | mean/SD across seeds |
| `src/graph_stats.py` | homophily and neighbor-prediction statistics |
| `src/plot_neighbor_study.py` | accuracy-vs-shots / shot-saving figure |
| `src/plot_robustness.py` | evidence gain vs homophily figure |

## Outputs

Kept in version control (`.gitignore`): trained checkpoints, seed-level
summaries and the final report. Everything else is regenerable.

| Path | Content |
|---|---|
| `artifacts/models/<dataset>/gcn_quantum/seed_<s>/` | `model.pt`, `analytic_outputs.npz` (val/test probabilities, node indices, degrees), `model_info.json`, `train_history.json` |
| `artifacts/summary/` | mean/SD across seeds: analytic, fixed-shot and AS results |
| `artifacts/neighbor_study/selected_policies.json` | candidates selected in screening (input of the confirmation run) |
| `artifacts/neighbor_study/final/report_test.csv` | final neighbor-policy report |
| `artifacts/finite_shots/`, `artifacts/adaptive_shots/` | per-seed realizations, calibration margins, per-node flip rates and readout distributions (regenerable) |
| `artifacts/neighbor_study/{screen,final}/` | per-repetition rows and matched-budget gains (regenerable, ~70MB) |
| `artifacts/fair_encoder/...` | GraphSAGE runs: summaries incl. `graph_stats.csv`, candidate lists, final reports (checkpoints not kept) |
| `artifacts/robustness/...` | controlled-homophily experiments: reports, summaries, candidate lists, figure (checkpoints not kept) |
| `artifacts/heterophily/...` | same layout for `config/heterophily.yaml` (checkpoints, summaries incl. `graph_stats.csv`, selection, final report kept) |
