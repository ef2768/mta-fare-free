from __future__ import annotations

import numpy as np

from analysis.estimate_part1 import project_simplex, solve_simplex
from analysis.regularized_synth import (
    solve_ridge_simplex,
    solve_ridge_simplex_nnls,
    solve_ridge_simplex_slsqp,
)


def test_project_simplex_returns_valid_weights() -> None:
    projected = project_simplex(np.array([-1.0, 0.3, 2.0]))
    assert np.all(projected >= 0)
    assert np.isclose(projected.sum(), 1)
    assert np.allclose(projected, [0, 0, 1])


def test_simplex_solver_recovers_convex_combination() -> None:
    donors = np.array(
        [
            [1.0, 3.0],
            [2.0, 4.0],
            [3.0, 5.0],
            [4.0, 6.0],
        ]
    )
    treated = donors @ np.array([0.25, 0.75])
    weights, success = solve_simplex(treated, donors)
    assert success
    assert np.all(weights >= 0)
    assert np.isclose(weights.sum(), 1)
    assert np.allclose(donors @ weights, treated, atol=1e-5)


def test_ridge_penalty_spreads_weights() -> None:
    donors = np.array(
        [
            [1.0, 1.0, 3.0],
            [2.0, 2.0, 4.0],
            [3.0, 3.0, 5.0],
        ]
    )
    treated = donors[:, 0]
    unpenalized, success_zero = solve_ridge_simplex(treated, donors, 0)
    penalized, success_ridge = solve_ridge_simplex(treated, donors, 1)
    assert success_zero and success_ridge
    assert np.isclose(penalized.sum(), 1)
    assert np.sum(penalized**2) <= np.sum(unpenalized**2) + 1e-8


def test_nnls_matches_slsqp_ridge_weights() -> None:
    rng = np.random.default_rng(0)
    donors = rng.normal(size=(12, 8))
    true_w = np.array([0.4, 0.25, 0.15, 0.1, 0.05, 0.05, 0.0, 0.0])
    treated = donors @ true_w + rng.normal(scale=0.01, size=12)
    for penalty in (0.0, 1e-3, 0.1, 1.0):
        nnls_w, ok_nnls = solve_ridge_simplex_nnls(treated, donors, penalty)
        slsqp_w, ok_slsqp = solve_ridge_simplex_slsqp(treated, donors, penalty)
        assert ok_nnls and ok_slsqp
        assert np.isclose(nnls_w.sum(), 1.0)
        assert np.all(nnls_w >= -1e-12)
        # Same simplex-ridge objective → weights agree closely.
        assert np.allclose(nnls_w, slsqp_w, atol=5e-3, rtol=5e-3)
