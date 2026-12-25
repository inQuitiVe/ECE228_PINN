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

The CPU time is summed over all cores.

**How accurate it is.** Trained without any flow data, our best run matches the velocity of the original authors' network: 4.64% against 4.75% mean error along the flow, and 18.60% against 18.47% across it. The [error table](#error-of-each-run) lists every run with all three quantities.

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

## Results

Errors are relative L2 errors against the CFD reference, averaged over the 41 snapshots from 0.1 s on. The flow starts from rest, so earlier relative errors are not meaningful.

### Insights

1. **Keep the optimizer where the data is.** Moving L-BFGS to the GPU removes a copy in every step. GPU utilization rises from 68% to 81%, the run is 1.23× faster, and the CPU time falls from 78 to 2.8 minutes.
2. **A long second stage pays off.** With the same recipe, 75,000 instead of 50,000 L-BFGS evaluations lower the error of all three quantities.
3. **The best run learns early times first.** It uses causal weights, 19,889 Adam steps and 69,521 L-BFGS evaluations, and has the lowest error of our eight runs in all three quantities.
4. **The second stage does not need the causal weights.** After 54,200 L-BFGS evaluations, the loss with and without them is almost equal (2.32 and 2.26 × 10⁻⁴ for ε = 30), so the plain loss is enough.
5. **One reference for everyone.** We scored the authors' own weights against our solver too. Their v error is 18.47%, ours 18.60%, and a grid twice as fine changes either by less than 1 point.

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
