# Physics-Informed Neural Network for Unsteady Cylinder Flow

[![CI](https://github.com/inQuitiVe/ECE228_PINN/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/ECE228_PINN/actions/workflows/ci.yml)

**Why it is needed.** A physics-informed neural network (PINN) learns a flow from its equations and its boundary and initial conditions, with no measured or simulated flow data. The price is training time, 1.6 to 4 hours per run here. In the original method, the optimizer of the long second stage (L-BFGS) runs on the CPU, and every step copies data between CPU and GPU. In our benchmark, the GPU was then only 68% busy.

**What I contributed.** In a team of four, I ported the method of Rao et al. to PyTorch, replaced its CPU optimizer with PyTorch's L-BFGS, which keeps all data on the GPU, and wrote the flow solver that all models are scored against.

| 1,000 loss evaluations of the same model | L-BFGS on the CPU (SciPy) | On the GPU (PyTorch) | Change |
|---|---|---|---|
| Run time | 204.1 s | 166.4 s | **1.23× faster** |
| GPU energy | 59.8 kJ | 53.2 kJ | **11% less** |
| CPU time | 78 min | 2.8 min | 28× less |
| Loss reached | 0.0162 | 0.0160 | about equal |

One run each. The CPU time is summed over all cores.

**How accurate it is.** The best of our eight runs, about 7 hours in two stages, matches the original authors' network in velocity but not in pressure:

| Mean error against our flow solver | u (along the flow) | v (across) | Pressure |
|---|---|---|---|
| Our best run | 4.64% | 18.60% | 8.89% |
| Original authors' network | 4.75% | 18.47% | 4.79% |

The flow is a small test case, which our conventional solver computes in about 3 seconds. The subject here is the cost and the accuracy of the training.

![Reproduced flow next to the CFD reference](assets/reproduce_vs_reference.gif)

## At a glance

| Property | Value |
|---|---|
| Problem | 2D incompressible flow around a cylinder, Reynolds number 10, 0 to 0.5 s |
| Network | 7 hidden layers of 50 units, about 136,000 training points in space and time |
| Reference | Own finite-difference flow solver, 220 × 82 grid |
| Check it yourself | Weights of 8 runs are included; the error table recomputes on a CPU |

```mermaid
flowchart TB
    subgraph training [Training: no flow data]
        direction LR
        pts["Points in x, y, t"] --> net["Network"]
        net --> loss["Loss: equations +<br/>boundary + initial state"]
        loss --> adam["Adam<br/>causal runs: early times first"]
        adam --> lbfgs["L-BFGS<br/>refines the result"]
    end
    subgraph evaluation [Evaluation]
        direction LR
        cfd["CFD reference"] --> err["Relative L2 error<br/>of u, v, pressure"]
    end
    training -->|trained network| evaluation
```

## What I did

This was a team project of four. My part:

| Stage | Work | Where |
|---|---|---|
| Reproduction | Ported the TensorFlow model to PyTorch and matched the original recipe | `src/unsteady.py`, `src/unsteady_strict_reproduce.py` |
| Reference | Wrote the CFD solver that the models are scored against | `data/reference/` |
| Speed | Replaced SciPy's optimizer with one that stays on the GPU, and measured both | [Optimizer speed](#optimizer-speed) |
| Training | Added causal weights, which make the network learn early times first | `src/unsteady_causal.py` |
| Evaluation | Error metrics, comparison of all runs, tests and CI | `src/bench_unsteady.py`, `scripts/recompute_table.py`, `tests/` |

A teammate studied where to place the training points for the steady flow ([`src/steady/`](src/steady)). Two others explored network variants and a 3D extension, which are not in this repository.

## Method

**Network.** The input is a point (x, y, t). The outputs are a stream function ψ, the pressure and three stresses. The velocity comes from the derivatives of ψ (u = ∂ψ/∂y, v = −∂ψ/∂x), so the flow conserves mass by construction.

**Loss.** The network is trained to satisfy the momentum and stress equations at the training points, together with the walls, the inlet, the outlet and the state at rest at t = 0. No CFD values are used.

**Causal weights** (Wang et al.). A normal loss treats all times alike, although later flow depends on earlier flow. Time is therefore split into M = 32 bins, and the equation error of bin i is multiplied by

w<sub>i</sub> = exp(−(ε/M) · Σ<sub>k&lt;i</sub> L<sub>k</sub>), where L<sub>k</sub> is the current error of bin k.

A late bin counts fully only once all earlier bins are solved. A larger ε enforces this order more strictly.

**Two training stages.** Adam comes first. L-BFGS, an optimizer that also uses curvature information, then refines the result. In the second stage the causal weights are either kept (*frozen*) or removed (*uniform*).

## Experiments

| What is tested | How | Result | Command |
|---|---|---|---|
| Error table | Recomputed from the stored weights | Match (also in CI) | `python3 scripts/recompute_table.py --check` |
| Physics and losses | Zero divergence; causal loss equals the plain loss at ε = 0 | Pass | `python3 -m pytest` |
| Training scripts | A few iterations of each on a CPU | Run | see [docs/experiments.md](docs/experiments.md) |
| CFD reference | Regenerated with the included solver and compared | Match (also in CI) | `python3 data/reference/gen_unsteady_reference.py --out ref.mat` |
| Grid size | All models scored again on a grid twice as fine | Same best run among ours | `results/re10/summary_fine_grid.csv` |

**Not covered:**
- The full trainings were not repeated for this README. One takes 1.6 to 4 hours on a CUDA GPU, and the best model about 7 hours in two stages.
- The runs differ in Adam steps, learning rate and length, and the training points were not seeded. The table therefore compares runs, not methods.
- A Reynolds number 100 setup is included, but has no trained result.

## Results

Errors are relative L2 errors against the CFD reference, averaged over the 41 snapshots from 0.1 s on. The flow starts from rest, so earlier relative errors are not meaningful.

### Insights

1. **The benefit of causal weights is not proven.** The best causal model beats the longest baseline by 0.5 / 2.0 / 0.2 percentage points (u / v / pressure). It also had about 10,000 more Adam steps and a different learning rate, and two runs of one recipe already differ by 0.5 / 0.7 / 2.6 points. A fair test needs equal settings and several seeds.
2. **Keeping or removing the causal weights in the second stage makes no difference at equal length.** After 54,200 L-BFGS evaluations, the frozen and uniform losses were almost equal (2.32 and 2.26 × 10⁻⁴ for ε = 30). The uniform run then continued to 1.53 × 10⁻⁴. The frozen run, when restarted, stopped after 1,085 more evaluations. The cause was not tested.
3. **Average errors hide when the model fails.** For the best model, the pressure error is 44% in the last three snapshots and 6.1% on average before them. The authors' weights reach only 13% there.
4. **The v error is not specific to our training.** The authors' own weights have an 18.47% v error on the same reference, and a finer reference grid changes it by less than 1 point. Other approximations in the reference were not tested.

### Error of each run

| Run | Adam steps | L-BFGS evaluations | Mean error u / v / p (%) |
|---|---|---|---|
| Authors' weights, `rao_original` | – | – | 4.75 / 18.47 / 4.79 |
| Original recipe with SciPy, `reproduce` | 5,000 | 63,264 | 5.30 / 19.86 / 10.79 |
| GPU optimizer, `gpu_resident` | 10,000 | 52,576 | 5.94 / 22.23 / 10.31 |
| Same recipe, second run, `fixed_beta_50k` | 10,000 | 50,000 | 6.48 / 22.90 / 12.92 |
| Same recipe, longer, `gpu_resident_75k` | 10,000 | 75,038 | 5.15 / 20.61 / 9.09 |
| Causal ε = 30, frozen, `causal_eps30_frozen` | 20,000 | 54,429 | 5.22 / 20.38 / 11.03 |
| **Causal ε = 30, uniform**, `causal_eps30_uniform` | 19,889 | 69,521 | **4.64 / 18.60 / 8.89** |
| Causal ε = 50, frozen, `causal_eps50_frozen` | 20,000 | 54,333 | 5.34 / 19.86 / 10.10 |
| Causal ε = 50, uniform, `causal_eps50_uniform` | 20,000 | 66,498 | 4.96 / 19.21 / 9.70 |

*L-BFGS evaluations* count how often the loss was computed in the second stage.

The best model at 0.4 s:

![Best model, reference and their difference at 0.4 s](assets/best_model_fields.png)

### Optimizer speed

SciPy's L-BFGS runs on the CPU, so every step copies the parameters and gradients between CPU and GPU. PyTorch's version keeps them on the GPU. Each ran 1,000 loss evaluations of the same model once.

| | SciPy | PyTorch on GPU | Change |
|---|---|---|---|
| Time | 204.1 s | 166.4 s | 1.23× faster |
| CPU time | 78 min | 2.8 min | 28× less |
| GPU energy | 59.8 kJ | 53.2 kJ | 11% lower |
| GPU utilization | 68% | 81% | +13 points |

### What did not work

Automatic balancing of the loss terms (GradNorm) made training worse. Our first version, which differs from the published formula, reached 21.7% / 57.9% / 29.2% with the same number of steps as fixed weights (6.48% / 22.90% / 12.92%). The published formula without a weight limit, trained with Adam only, fell to almost no flow. Details are in [docs/experiments.md](docs/experiments.md#loss-balancing).

## Run it

Python 3.10 or later. The checks need no GPU:

```bash
git clone https://github.com/inQuitiVe/ECE228_PINN.git
cd ECE228_PINN
python3 -m pip install -r requirements.txt pytest
python3 -m pytest
python3 scripts/recompute_table.py --check
```

The commands for the best model and all other runs are in [docs/experiments.md](docs/experiments.md).

```
src/             models, trainers and benchmark
src/steady/      teammate's steady-flow study (TensorFlow 2)
scripts/         training, benchmark and table scripts
data/reference/  CFD solver and reference data
results/re10/    weights and errors of each run in the table
results/         training logs and the other experiments
tests/, docs/    tests and experiment notes
```

## Credits

Team project for ECE 228 at UC San Diego, 2026.

- The method, the original code and the weights and Fluent data in `results/reference/` are from C. Rao, H. Sun and Y. Liu, [*Physics-informed deep learning for incompressible laminar flows*](https://arxiv.org/abs/2002.10558), and their repository [PINN-laminar-flow](https://github.com/Raocp/PINN-laminar-flow).
- Causal weights are from S. Wang, S. Sankaran and P. Perdikaris, [*Respecting causality for training physics-informed neural networks*](https://arxiv.org/abs/2203.07404).
