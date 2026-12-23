#!/usr/bin/env python3
"""Recompute the Re=10 error table from the stored weights. Runs on a CPU.

    python3 scripts/recompute_table.py            # print the table
    python3 scripts/recompute_table.py --check    # also compare with results/re10/summary.csv
    python3 scripts/recompute_table.py --write results/re10/summary.csv

Errors are relative L2 errors in percent. "mean" averages the per-snapshot errors
over the snapshots with t >= 0.1 s; "global" stacks all snapshots first. Pressure is
compared after removing its spatial mean.
"""

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.io
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from unsteady import PINNLaminarFlowTransient  # noqa: E402

RE10 = ROOT / "results" / "re10"
RAO = ROOT / "results/reference/pinn_laminar_flow_original/unsteady/uvNN.pickle"
RUNS = [
    "rao_original",
    "reproduce",
    "gpu_resident",
    "fixed_beta_50k",
    "gpu_resident_75k",
    "causal_eps30_frozen",
    "causal_eps30_uniform",
    "causal_eps50_frozen",
    "causal_eps50_uniform",
]
SETTINGS = ["adam_iters", "adam_lr", "adam_scheduler", "lbfgs_backend", "lbfgs_evals", "training_loss"]
METRICS = ["mean_u", "mean_v", "mean_p", "global_u", "global_v", "global_p"]
T_DEVELOPED = 0.1


class NumpyUnpickler(pickle.Unpickler):
    """Load a pickle of numpy arrays and refuse everything else."""

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" or (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_model(run):
    """Return (model, config) for a run name in RUNS."""
    if run == "rao_original":  # TensorFlow layout: weights are (inputs, outputs)
        with open(RAO, "rb") as handle:
            weights, biases = NumpyUnpickler(handle, encoding="latin1").load()
        layers = [weights[0].shape[0]] + [w.shape[1] for w in weights]
        state = {}
        for i, (w, b) in enumerate(zip(weights, biases)):
            state[f"network.network.{2 * i}.weight"] = torch.tensor(np.asarray(w).T.copy())
            state[f"network.network.{2 * i}.bias"] = torch.tensor(np.asarray(b).reshape(-1))
        config = {"uv_layers": layers, "lb": [0.0, 0.0, 0.0], "ub": [1.1, 0.41, 0.5], "mu": 0.005}
    else:
        saved = torch.load(RE10 / run / "model.pt", map_location="cpu", weights_only=True)
        state, config = saved["model_state_dict"], saved["config"]
    model = PINNLaminarFlowTransient(config["uv_layers"], config["lb"], config["ub"], mu=config["mu"])
    model.load_state_dict(state)
    return model, config


def load_reference(path):
    mat = scipy.io.loadmat(path)
    return {"x": mat["x"].ravel(), "y": mat["y"].ravel(), "t": mat["t"].ravel(),
            "u": mat["u"], "v": mat["v"], "p": mat["p"] - mat["p"].mean(axis=0)}


def predict(model, ref, snapshots):
    """Predicted fields at the reference points; pressure has zero spatial mean."""
    fields = {"u": [], "v": [], "p": []}
    for k in snapshots:
        t = np.full(ref["x"].shape, ref["t"][k])
        for name, values in zip("uvp", model.predict(ref["x"], ref["y"], t)):
            fields[name].append(values.ravel())
    fields = {name: np.stack(values, axis=1) for name, values in fields.items()}
    fields["p"] = fields["p"] - fields["p"].mean(axis=0)
    return fields


def snapshot_errors(pred, true):
    return np.linalg.norm(pred - true, axis=0) / np.linalg.norm(true, axis=0)


def score(model, ref):
    snapshots = np.arange(len(ref["t"]))
    developed = ref["t"] >= T_DEVELOPED
    pred = predict(model, ref, snapshots)
    row = {}
    for name in "uvp":
        errors = snapshot_errors(pred[name][:, developed], ref[name][:, developed])
        row[f"mean_{name}"] = 100 * float(errors.mean())
        row[f"global_{name}"] = 100 * float(np.linalg.norm(pred[name] - ref[name]) / np.linalg.norm(ref[name]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=str(ROOT / "data/reference/unsteady_reference.mat"))
    parser.add_argument("--write", metavar="CSV", help="write the table to this file")
    parser.add_argument("--check", action="store_true",
                        help="fail if an error differs from results/re10/summary.csv by more than 0.02 points")
    args = parser.parse_args()

    ref = load_reference(args.reference)
    rows = []
    print(f"{'run':22s}{'L-BFGS evals':>13s}{'loss':>11s}   mean u / v / p (%)       global u / v / p (%)")
    for run in RUNS:
        model, config = load_model(run)
        row = {"run": run, **{k: config.get(k, "") for k in SETTINGS}, **score(model, ref)}
        rows.append(row)
        loss = f"{row['training_loss']:.2e}" if row["training_loss"] != "" else "-"
        print(f"{run:22s}{str(row['lbfgs_evals'] or '-'):>13s}{loss:>11s}   "
              + " / ".join(f"{row[k]:5.2f}" for k in METRICS[:3]) + "    "
              + " / ".join(f"{row[k]:5.2f}" for k in METRICS[3:]), flush=True)

    if args.write:
        with open(args.write, "w", newline="") as handle:
            writer = csv.DictWriter(handle, ["run"] + SETTINGS + METRICS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                loss = row["training_loss"]
                writer.writerow({**row, "training_loss": f"{loss:.3e}" if loss != "" else "",
                                 **{k: f"{row[k]:.3f}" for k in METRICS}})
    if args.check:
        with open(RE10 / "summary.csv", newline="") as handle:
            stored = {r["run"]: r for r in csv.DictReader(handle)}
        worst = max(abs(row[k] - float(stored[row["run"]][k])) for row in rows for k in METRICS)
        print(f"largest difference from results/re10/summary.csv: {worst:.4f} points")
        if worst > 0.02:
            raise SystemExit("the recomputed errors do not match results/re10/summary.csv")


if __name__ == "__main__":
    main()
