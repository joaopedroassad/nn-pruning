# nn-pruning

Self-supervised, iterative neural-network pruning with a ConsFormer-style learned solver.

## Goal

Pruning a trained network means choosing exactly *k* weights to keep. The damage from removing weights is not additive, because weights interact: two can do the same job, or cancel each other out. That makes pruning a combinatorial problem.

This project trains a Transformer, adapted from [ConsFormer](https://github.com/khalil-research/ConsFormer) (Xu et al., ICML 2025), to **iteratively repair pruning masks**. It is trained without labels and always enforces exact-k sparsity. For each output row of a linear layer, it minimises the exact reconstruction damage

```
S(m) = dᵀ C d,   d = w ⊙ (1 − m),   C = XᵀX / B
```

where `w` is the row's weights, `m` the keep-mask and `X` the layer's calibration inputs. After a mask is chosen, the kept weights can be refitted by least squares on the same inputs (the *fix*), which never increases S.

It is compared on the same objective, and on final accuracy, against magnitude pruning, Wanda, greedy removal and an exact solver (Gurobi), on MLPs trained on MNIST, Fashion-MNIST and KMNIST. The focus is high sparsity (80–98%).

## Results so far

### 1. Baselines: greedy plus the fix is the one to beat

3,240 pruning runs: 27 networks × 4 methods × 6 sparsities × 5 modes (with or without the fix, and pruning layers independently or sequentially).

![Baselines on MNIST ReLU-128](results/baselines_mnist_relu128.png)

- **Greedy removal is the best baseline almost everywhere.** With the fix at 80% sparsity, test accuracy is 95.9% on MNIST (dense 97.9%), 84.8% on Fashion-MNIST (88.9%) and 80.5% on KMNIST (89.8%).
- **The fix is the biggest single lever.** For greedy at 80% on MNIST, it raises accuracy from 86.2% to 95.9%.
- **Giving every row the same budget collapses at 90% and above.** On the reference MLP from the Combinatorial Brain Surgeon paper, magnitude pruning at 90% gets 90.3% with one global budget, but 44.6% when every row keeps the same number of weights.

### 2. Greedy is already near-optimal on S

Gurobi solved 3,396 rows exactly or near-exactly, including every first-layer row (784 inputs) at 80–98% sparsity. 1,748 of 1,824 first-layer rows were proved optimal.

| Sparsity | Greedy | Wanda | Magnitude |
|---|---|---|---|
| 80% | 3–7% | 97–230% | 171–801% |
| 90% | 0.0–0.7% | 27–128% | 65–335% |
| 95–98% | 0.0–0.1% | 0–55% | 7–137% |

The table shows each method's median damage above Gurobi's best mask, as the range over the three layer positions. On S, greedy leaves almost nothing for a better solver to win at high sparsity.

### 3. Scoring masks after the fix changes which mask is best

S judges a mask with the kept weights frozen, but the fix always follows. S_fix is the damage left *after* the fix. It is the least-squares residual of reproducing the layer's original output from the kept inputs.

- **On 1,300 toy problems (260 rows of 20 inputs, each at 5 sparsities, brute-forced over every mask),** the mask that is optimal for S is a median 23–67% worse after the fix than the best mask for S_fix.
- **Fix-aware greedy** removes, one at a time, the weight whose removal adds the least damage after refitting the rest (Optimal Brain Surgeon-style updates). It is much closer to the S_fix optimum (median 0.5–13% above), but still not optimal.
- **It changes accuracy a lot.** Same fix, only the selection differs:

| Network (dense accuracy) | 90%, greedy + fix | 90%, fix-aware greedy | 95%, greedy + fix | 95%, fix-aware greedy |
|---|---|---|---|---|
| MNIST ReLU-128 (97.95%) | 76.0% | **93.9%** | 27.2% | **73.9%** |
| Fashion-MNIST ReLU-128 (88.80%) | 44.4% | **82.4%** | 26.0% | **65.2%** |
| KMNIST ReLU-128 (89.72%) | 53.2% | **68.8%** | 24.8% | **47.4%** |

Fix-aware greedy wins 29 of 30 network and sparsity settings.

### 4. The learned solver

ConsFormer was trained on S over 2,434 rows from 13 training networks. Settings were chosen on 2 held-out validation networks, over 11 runs: depth, Gumbel-softmax vs straight-through, the fraction of weights edited per step, attention bias on or off, and 5 seeds. The best setting is 3 layers, Gumbel-softmax, editing about half the weights per step. Training all 11 runs took 5.9 GPU-hours.

The table shows median damage relative to greedy (1.00 = equal to greedy) on the validation networks, after 200 steps from a random mask:

| Sparsity | First layer: Wanda | First layer: ConsFormer | Hidden layers: Wanda | Hidden layers: ConsFormer |
|---|---|---|---|---|
| 50% | **3.9** | 17.6 | 3.2 | **2.9** |
| 70% | 4.5 | **3.2** | 3.5 | **1.6** |
| 80% | 4.2 | **2.1** | 3.0 | **1.4** |
| 90% | 2.7 | **1.5** | 2.0 | **1.1** |
| 95% | 1.7 | **1.3** | 1.4 | **1.00** |
| 98% | 1.3 | **1.2** | 1.2 | **1.00** |

- **It beats magnitude everywhere, and Wanda everywhere except first-layer rows at 50%.**
- **It matches greedy on hidden-layer rows at 95–98%, but doesn't beat it.** When starting from greedy's own mask, it finds an improvement on only 0–7% of rows.
- **The attention bias made no measurable difference on S.** 1.302 without it vs 1.328 with it on the validation metric, inside the seed spread of ±0.03.
- **Training on first-layer rows doesn't hurt hidden layers.** Five models trained on hidden-layer rows only matched the mixed models within the seed spread at 90–98% sparsity, and were slightly worse at 80%.

On 8 test networks it never saw in training, each with a dataset (KMNIST), activation (tanh) or width that no training network had, the same comparison gives:

| Sparsity | First layer: Wanda | First layer: ConsFormer | Hidden layers: Wanda | Hidden layers: ConsFormer |
|---|---|---|---|---|
| 50% | **5.9** | 8.9 | 3.7 | **3.0** |
| 70% | 5.4 | **2.6** | 3.7 | **2.1** |
| 80% | 3.9 | **2.0** | 3.1 | **1.8** |
| 90% | 2.3 | **1.5** | 1.9 | **1.3** |
| 95% | 1.6 | **1.3** | 1.4 | **1.10** |
| 98% | 1.2 | **1.1** | 1.2 | **1.02** |

### 5. Accuracy of the pruned networks

The same model then pruned every layer of each network in turn, and the pruned networks were scored on their test sets. There are two versions: masks only, and masks followed by the least-squares fix, refitted at each layer so the pruned network tracks the dense network's outputs. The table shows median test accuracy (%) on the same 8 unseen test networks:

| Sparsity | With fix: ConsFormer | With fix: greedy | With fix: Wanda | Masks only: ConsFormer | Masks only: greedy | Masks only: Wanda |
|---|---|---|---|---|---|---|
| 50% | 89.1 | 89.2 | 89.1 | 87.9 | 88.9 | 87.3 |
| 70% | 87.3 | 87.0 | 87.0 | 79.9 | 84.0 | 76.9 |
| 80% | 81.1 | 82.0 | 80.7 | 66.9 | 73.1 | 58.7 |
| 90% | 59.7 | 58.0 | 53.7 | 34.5 | 41.2 | 31.3 |
| 95% | 33.1 | 37.7 | 31.5 | 18.8 | 23.0 | 16.1 |
| 98% | 18.3 | 19.3 | 22.7 | 16.3 | 17.1 | 11.2 |

- **With the fix, ConsFormer is level with greedy.** It beats greedy on 2–5 of the 8 networks at each sparsity, and the median difference per network is between −2.0 and +0.4 points. Against Wanda, the median gain is 1.0 point at 80% and 4.3 at 90%.
- **Masks only, greedy is clearly more accurate,** as its lower S predicts. ConsFormer loses to greedy on every network at 50–80%, by a median of 2.4 points at 70% and 6.9 at 80%. It still beats Wanda by 4.3 and 11.0 points.
- **At 95–98% every method is close to chance (10%) on most networks,** so those rows are mostly noise.

### What this means

On S, greedy is close to optimal, so there is little room for a learned solver. That matches what ConsFormer achieves, both on S and on the pruned networks' accuracy: better than the one-shot heuristics, not better than greedy. The weight interactions matter much more once the fix is accounted for. Training ConsFormer on S_fix, against fix-aware greedy, is the next experiment.

**Still to come:**
- the Combinatorial Brain Surgeon's swap search as a baseline;
- per-layer budget allocation.

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The exact-solver baseline needs a Gurobi licence. A free academic licence is available at [gurobi.com/academia](https://www.gurobi.com/academia/). Rows with more than about 200 inputs exceed the size-limited licence that pip installs.

## Reproducing

Each script has its settings at the top. Results go to `results/`, and networks and checkpoints to `nets/` (not committed).

| Step | Command |
|---|---|
| Train the 27 networks and check them | `python src/train_nets.py` |
| Baseline sweep, then figures | `python experiments/baseline_sweep.py`, then `python experiments/plot_baselines.py` |
| Gap to Gurobi | `python experiments/exact_gaps.py` |
| Fix-aware score experiment | `python experiments/fix_aware_gaps.py` |
| Train ConsFormer (11 runs) | `python experiments/train_consformer.py` |
| Compare ConsFormer with the baselines on the validation and test networks | `python experiments/consformer_vs_baselines.py` |
| Test accuracy of networks pruned with ConsFormer | `python experiments/consformer_accuracy.py` (needs the baseline sweep's results) |

Each experiment has a matching check script: `check_baselines.py`, `check_exact.py`, `check_fix_aware.py` and `check_consformer.py`.

## Layout

```
src/
  train_nets.py    datasets, the network population, accuracy
  scores.py        covariance C, damage S, the least-squares fix
  baselines.py     random, magnitude, Wanda, greedy, fix-aware greedy
  exact.py         brute force and Gurobi for single rows
  prune.py         layer-by-layer pruning (independent or sequential, with or without the fix)
  consformer.py    the learned solver
  evaluate.py      CSV helpers
experiments/       one script per experiment, plus check scripts
results/           CSVs, figures and the training log
```

## Acknowledgements

The solver's structure follows [ConsFormer](https://github.com/khalil-research/ConsFormer) by Xu, Li, Sanner and Khalil, used under the MIT licence:

> Copyright (c) 2025 khalil-research

The reference MLP and the global-budget comparison come from [the Combinatorial Brain Surgeon](https://github.com/yuxwind/CBS) (Yu et al., ICML 2022).
