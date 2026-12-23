# Results

| Folder | Content |
|---|---|
| `re10/` | Every run in the README table: weights (`model.pt`), error per snapshot (`snapshot_metrics.csv`) and v diagnostics |
| `re10/summary.csv` | Settings and errors of all runs, written by `scripts/recompute_table.py` |
| `re10/summary_fine_grid.csv` | The same errors against a reference on a grid twice as fine |
| `re10/progress/` | Errors of the ε = 50 frozen run at four points of its training |
| `logs/` | Training logs and loss histories of the causal runs |
| `phase1_reproduction/` | Logs and errors of the two baselines, including earlier checkpoints |
| `phase3_re100_reference/` | Log of the Reynolds number 100 reference solution |
| `phase4a_loss_balancing/` | GradNorm runs |
| `experiments/lbfgs_backend_benchmark/` | SciPy against PyTorch L-BFGS timing and GPU samples |
| `experiments/steady_adaptive_sweep/` | Steady-flow study (teammate's work) |
| `reference/` | Weights and Fluent data of the original authors, and their errors on our reference |

`model.pt` holds only the network weights and settings. The history and optimizer state of the original checkpoints were removed.

The log of `gpu_resident` in `phase1_reproduction/vanilla_pytorch/` stops at 14,000 L-BFGS evaluations. Logs of the later sessions are in `re10/gpu_resident/logs/`.
