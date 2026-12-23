"""Latin hypercube sampling, seeded by ``np.random.seed``."""

import numpy as np


def lhs(n, samples):
    """Return ``samples`` points in [0, 1]^n with one point per 1/samples slice of every axis.

    This is the default ("classic") design of pyDOE2, which cannot be installed on
    Python 3.12 or later. pyDOE2 draws from its own unseeded generator, so the
    collocation points changed between runs even with a fixed seed. This version
    draws from numpy's global generator and repeats under ``np.random.seed``.
    """
    edges = np.linspace(0.0, 1.0, samples + 1)
    points = edges[:-1, None] + np.random.rand(samples, n) * np.diff(edges)[:, None]
    for j in range(n):
        points[:, j] = points[np.random.permutation(samples), j]
    return points
