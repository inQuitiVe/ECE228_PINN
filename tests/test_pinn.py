"""Fast CPU tests: sampling, the model's physics constraints, the losses and the stored results."""

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import recompute_table as table  # noqa: E402
import unsteady  # noqa: E402
import unsteady_causal as causal  # noqa: E402
from loss_balancers import TERM_KEYS, make_balancer  # noqa: E402
from sampling import lhs  # noqa: E402

LB, UB = [0.0, 0.0, 0.0], [1.1, 0.41, 0.5]
STORED_RUNS = [r for r in table.RUNS if r != "rao_original"]


@pytest.fixture(scope="module")
def data():
    """The real training set, thinned to a few hundred points per term."""
    np.random.seed(0)
    full = unsteady.build_training_data("cpu")
    thin = {}
    for key, value in full.items():
        if torch.is_tensor(value):
            value = value.detach()[:: max(1, len(value) // 400)].clone()
            value.requires_grad_(key[:2] in ("x_", "y_", "t_"))
        thin[key] = value
    return thin


@pytest.fixture
def model():
    torch.manual_seed(0)
    return unsteady.PINNLaminarFlowTransient([3, 20, 20, 5], LB, UB)


def test_lhs_has_one_point_per_slice_and_follows_the_seed():
    np.random.seed(7)
    points = lhs(3, 500)
    for j in range(3):
        assert sorted((points[:, j] * 500).astype(int)) == list(range(500))
    np.random.seed(7)
    assert np.array_equal(points, lhs(3, 500))


def test_collocation_points_avoid_the_cylinder():
    np.random.seed(0)
    full = unsteady.build_training_data("cpu")
    distance = torch.hypot(full["x_c"] - 0.2, full["y_c"] - 0.2)
    assert distance.min() > 0.05 - 1e-6


def test_stream_function_makes_the_flow_divergence_free(model, data):
    x, y, t = (data[k] for k in ("x_c", "y_c", "t_c"))
    u, v, *_ = model.net_uv(x, y, t)
    divergence = unsteady.gradients(u, x) + unsteady.gradients(v, y)
    assert divergence.abs().max() < 1e-4 * unsteady.gradients(u, x).abs().max()


@pytest.mark.parametrize("mode", ["duration", "count"])
def test_causal_loss_without_causality_equals_the_plain_loss(model, data, mode):
    bins = causal.compute_bins(data["t_c"], 32, 0.5, mode, "cpu")
    weighted = causal.build_causal_loss(model, data, (*bins, 32), eps=0.0)["loss"]
    assert weighted.item() == pytest.approx(unsteady.build_loss(model, data)["loss"].item(), rel=1e-5)


def test_causal_weights_start_at_one_and_never_increase(model, data):
    bins = causal.compute_bins(data["t_c"], 32, 0.5, "duration", "cpu")
    _, _, per_bin, weights = causal.causal_loss_f(model, data, (*bins, 32), eps=30.0)
    assert weights[0] == 1.0 and (weights.diff() <= 0).all()
    expected = torch.exp(-30.0 / 32 * per_bin[:5].sum())
    assert weights[5].item() == pytest.approx(expected.item(), rel=1e-4)


def test_fixed_weights_of_the_balancer_match_the_plain_loss(model, data):
    losses = unsteady.build_loss(model, data)
    total = make_balancer("none").compute_total({k: losses[k] for k in TERM_KEYS})
    assert total.item() == pytest.approx(losses["loss"].item(), rel=1e-6)


@pytest.mark.parametrize("run", STORED_RUNS)
def test_stored_weights_reproduce_the_recorded_errors(run):
    ref = table.load_reference(ROOT / "data/reference/unsteady_reference.mat")
    model, _ = table.load_model(run)
    snapshots = [20, 35, 50]
    pred = table.predict(model, ref, snapshots)
    with open(table.RE10 / run / "snapshot_metrics.csv", newline="") as handle:
        recorded = list(csv.DictReader(handle))
    for name in "uvp":
        errors = table.snapshot_errors(pred[name], ref[name][:, snapshots])
        assert errors == pytest.approx([float(recorded[k][f"l2_{name}"]) for k in snapshots], rel=1e-3)


def test_summary_matches_the_recorded_errors():
    with open(table.RE10 / "summary.csv", newline="") as handle:
        summary = {r["run"]: r for r in csv.DictReader(handle)}
    for run in STORED_RUNS:
        with open(table.RE10 / run / "snapshot_metrics.csv", newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if float(r["t"]) >= table.T_DEVELOPED]
        for name in "uvp":
            mean = 100 * np.mean([float(r[f"l2_{name}"]) for r in rows])
            assert float(summary[run][f"mean_{name}"]) == pytest.approx(mean, abs=0.002)


def test_readme_table_matches_the_summary():
    with open(table.RE10 / "summary.csv", newline="") as handle:
        summary = {r["run"]: r for r in csv.DictReader(handle)}
    rows = re.findall(r"^\|.*?`(\w+)`.*\|\s*\**([\d.]+) / ([\d.]+) / ([\d.]+)\**\s*\|$",
                      (ROOT / "README.md").read_text(), flags=re.M)
    assert {r[0] for r in rows} == set(table.RUNS)
    for run, *errors in rows:
        stored = [float(summary[run][f"mean_{n}"]) for n in "uvp"]
        assert [float(e) for e in errors] == pytest.approx(stored, abs=0.0056), run
