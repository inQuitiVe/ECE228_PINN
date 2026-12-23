#!/usr/bin/env python3
"""Plot reference, prediction and difference of a stored Re=10 run (CPU).

    python3 scripts/plot_fields.py causal_eps30_uniform --time 0.5 --out fields.png
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import recompute_table as table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=table.RUNS)
    parser.add_argument("--time", type=float, default=0.5)
    parser.add_argument("--out", default="fields.png")
    args = parser.parse_args()

    ref = table.load_reference(table.ROOT / "data/reference/unsteady_reference.mat")
    model, _ = table.load_model(args.run)
    k = int(np.argmin(np.abs(ref["t"] - args.time)))
    pred = table.predict(model, ref, [k])

    xs, col = np.unique(ref["x"], return_inverse=True)
    ys, row = np.unique(ref["y"], return_inverse=True)

    def image(values):
        grid = np.full((len(ys), len(xs)), np.nan)  # the cylinder stays empty
        grid[row, col] = values
        return grid

    names = {"u": "u (m/s)", "v": "v (m/s)", "p": "pressure (mean removed)"}
    fig, axes = plt.subplots(3, 3, figsize=(13, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for axis_row, (name, label) in zip(axes, names.items()):
        true, got = ref[name][:, k], pred[name][:, 0]
        if name == "u":
            style = {"cmap": "viridis", "vmin": min(true.min(), got.min()), "vmax": max(true.max(), got.max())}
        else:
            limit = max(np.abs(true).max(), np.abs(got).max())
            style = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}
        gap = np.abs(got - true).max()
        panels = [(true, style), (got, style), (got - true, {"cmap": "RdBu_r", "vmin": -gap, "vmax": gap})]
        for ax, (values, kw) in zip(axis_row, panels):
            mesh = ax.pcolormesh(xs, ys, image(values), shading="nearest", rasterized=True, **kw)
            ax.set_aspect("equal")
            fig.colorbar(mesh, ax=ax, shrink=0.85)
        axis_row[0].set_ylabel(f"{label}\ny (m)")
    for ax, title in zip(axes[0], ("CFD reference", "Network", "Network − reference")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("x (m)")
    fig.savefig(args.out, dpi=110)
    print(f"t = {ref['t'][k]:.2f} s, saved {args.out}")


if __name__ == "__main__":
    main()
