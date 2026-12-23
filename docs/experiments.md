# Experiment notes

Commands, settings and data sources behind the [README](../README.md). Run all commands from the repository root.

## Commands

Full trainings took 1.6 to 4 hours each on a CUDA GPU. The best model needs both stages below, about 7 hours. `--device cpu` works for a short trial. Add `--adam-iters 2 --lbfgs-iters 1 --num-frames 2` to run only a few iterations. All training points need about 10 GB of memory. The causal trainer accepts `--points 5000` for a trial with about 2 GB.

| Run in the table | Command |
|---|---|
| `reproduce` | `python3 src/unsteady_strict_reproduce.py --exp-name my_reproduce --lbfgs-backend scipy --save-best` |
| `gpu_resident` | `bash scripts/train_unsteady.sh --exp-name my_gpu --lbfgs-iters 50000`, then `bash scripts/resume_unsteady.sh --exp-name my_gpu --lbfgs-iters 2576` |
| `gpu_resident_75k` | the same with about 73,500 and then 1,500 iterations |
| `fixed_beta_50k` | `bash scripts/train_balanced.sh --balancer none --exp-name my_fixed --lbfgs-iters 50000` |
| `causal_eps30_frozen` | stage 1 below, which includes the frozen L-BFGS stage |
| `causal_eps30_uniform` (best) | stage 1, then stage 2 below |

```bash
# Stage 1: Adam with causal weights, then L-BFGS with the weights kept (frozen)
bash scripts/train_causal.sh --causal-eps 30 --adam-iters 20000 --exp-name my_eps30 \
    --early-stop-patience 0 --early-stop-warmup 0

# Stage 2: restart from the best Adam state, L-BFGS on the plain loss (uniform)
python3 src/unsteady_causal.py --causal-eps 30 --causal-lbfgs uniform --adam-iters 0 --lbfgs-iters 100000 \
    --load-checkpoint results/checkpoints/my_eps30/best.pt --exp-name my_eps30_uniform

# Score any checkpoint and draw the comparison plots
python3 src/bench_unsteady.py --exp-name my_eps30_uniform \
    --checkpoint results/checkpoints/my_eps30_uniform/latest_lbfgs.pt

# Plot a stored run
python3 scripts/plot_fields.py causal_eps30_uniform --time 0.4 --out fields.png
```

The recorded runs cannot be repeated exactly. Their training points came from pyDOE2, which ignores the seed. The current code draws them with a seeded generator that uses the same method (`src/sampling.py`).

## Settings of each run

| Run | Adam | Learning rate | L-BFGS evaluations | Final plain loss |
|---|---|---|---|---|
| `reproduce` | 5,000 | 5e-4 | 63,264 (SciPy) | 2.10e-4 |
| `gpu_resident` | 10,000 | 5e-4 | 52,576 | 2.99e-4 |
| `fixed_beta_50k` | 10,000 | 5e-4 | 50,000 | 3.10e-4 |
| `gpu_resident_75k` | 10,000 | 5e-4 | 75,038 | 1.63e-4 |
| `causal_eps30_frozen` | 20,000 | 1e-3, reduced on plateau | 54,429 | 2.31e-4 |
| `causal_eps30_uniform` | 19,889 | 1e-3, reduced on plateau | 69,521 | 1.53e-4 |
| `causal_eps50_frozen` | 20,000 | 1e-3, reduced on plateau | 54,333 | 2.14e-4 |
| `causal_eps50_uniform` | 20,000 | 1e-3, reduced on plateau | 66,498 | 1.54e-4 |

- The values come from the counters stored in the original checkpoints and are also in `results/re10/summary.csv`.
- `reproduce` follows the original recipe: 80,000 base training points and truncated-normal initial weights. The other runs use 100,000 base points. All add 21,000 points near the cylinder and the walls, and the boundary points.
- `gpu_resident` and `gpu_resident_75k` were resumed once. Each resume restarts the L-BFGS history.
- The `frozen` runs were limited to 50,000 L-BFGS iterations. Their evaluation counts of about 54,400 fit this limit, because one iteration can need more than one evaluation.
- Both `frozen` runs were later restarted with a limit of 100,000. They stopped after 1,085 (ε = 30) and 1,770 (ε = 50) evaluations, at losses of 2.31e-4 and 2.11e-4 (`results/logs/causal_eps*_adam20k_lbfgscont/train.log`). The restart cleared the optimizer history and drew new training points, so this does not show why they stopped.

## Reference solution and grid size

`data/reference/gen_unsteady_reference.py` solves the same flow with a Chorin projection method, first-order upwind advection and a stair-step cylinder on a 220 × 82 grid. To test whether this grid causes the errors, the solver was run on a grid twice as fine and all models were scored again:

```bash
python3 data/reference/gen_unsteady_reference.py --nx 440 --ny 164 --dt 0.00025 --out fine.mat
python3 scripts/recompute_table.py --reference fine.mat --write results/re10/summary_fine_grid.csv
```

| Run | Default grid u / v / p (%) | Fine grid u / v / p (%) |
|---|---|---|
| Authors' weights | 4.75 / 18.47 / 4.79 | 4.02 / 17.86 / 4.30 |
| `gpu_resident_75k` | 5.15 / 20.61 / 9.09 | 4.59 / 19.89 / 9.31 |
| `causal_eps30_uniform` | 4.64 / 18.60 / 8.89 | 4.12 / 17.64 / 9.09 |

The errors change by at most 1 point, so the grid size does not explain the v error. The solver's other approximations were not tested.

## Loss balancing

GradNorm changes the weight of each loss term during training, based on the size of its gradient. All runs are in `results/phase4a_loss_balancing/`.

| Run | Training | Mean error u / v / p (%) |
|---|---|---|
| Fixed weights | Adam 10,000 + L-BFGS 50,000 | 6.48 / 22.90 / 12.92 |
| GradNorm, our first version (differs from the published formula) | Adam 10,000 + L-BFGS 50,000 | 21.72 / 57.86 / 29.20 |
| GradNorm as published, weights clipped | Adam only, best state of 40,000 | 99.83 / 94.48 / 100.16 |
| GradNorm as published, no clipping | Adam only, best state of 40,000 | 99.98 / 99.98 / 100.00 |

An error of 100% means that the network predicts almost no flow. With fixed weights, Adam alone also leaves large errors (47.8 / 100.6 / 77.9), so only the first two rows compare directly. The weights change during training, so the "best state" by loss is not always the most accurate one.

## Optimizer speed

Both backends ran 1,000 loss evaluations with the same script, `src/unsteady_strict_reproduce.py --lbfgs-backend {scipy,torch}`. Logs and `nvidia-smi` samples are in `results/experiments/lbfgs_backend_benchmark/`.

- GPU energy is the mean GPU power over all samples times the run time. CPU energy was not measured.
- The loss after 1,000 evaluations is 1.618e-2 with SciPy and 1.595e-2 with PyTorch.
- CPU time is the `user` time of the whole run: 78 min 20 s for SciPy and 2 min 47 s for PyTorch (`time_scipy.log`, `time_torch.log`).
- The course report names an RTX 3090. The logs do not record the GPU model.

## Steady-flow study (teammate's work)

`src/steady/` is a separate TensorFlow 2 study of the steady flow. It moves training points to where the equations are violated most. See [src/steady/README.md](../src/steady/README.md).

| Run | Training | Error u / v / p (%) |
|---|---|---|
| Fixed points | Adam 20,000 + L-BFGS 10,000 | 5.30 / 13.86 / 14.27 |
| Adaptive points | Adam 20,000 + L-BFGS 50,000 | 4.35 / 13.22 / 11.16 |

The adaptive run used five times as many L-BFGS evaluations, so the two do not show how much the point placement helps. The parameter sweep used much shorter trainings and has errors of 18 to 35% in u, 51 to 59% in v and 77 to 81% in pressure.

## Corrections to the course report

An earlier version of this repository contained a draft of the course report. The recorded data disagrees with it in these places:

| Report | Recorded data |
|---|---|
| All runs use 20,000 Adam steps at a learning rate of 1e-3 | Only the causal runs do. The baselines use 5,000 or 10,000 steps at 5e-4 |
| GPU baseline ends at a loss of 2.94e-3 | 2.99e-4. The report used a log that stops early |
| Removing the causal weights in L-BFGS gives a lower error | At equal length the loss is almost the same. The uniform runs then went on longer, and the reason was not tested |
| Global pressure errors of 22.5 to 28.5% | 8.4 to 10.3%. The script removed the mean over time instead of the mean over space. The mean errors were not affected |
