"""Unit tests for NNLS ridge-on-simplex synthetic control."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.regularized_synth import (
    leave_one_month_out_cv,
    solve_ridge_simplex,
    solve_ridge_simplex_nnls,
    solve_ridge_simplex_slsqp,
)


def _toy_pre() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    x = rng.normal(loc=10.0, scale=0.5, size=(12, 6))
    w = np.array([0.35, 0.25, 0.2, 0.1, 0.05, 0.05])
    y = x @ w + rng.normal(scale=0.02, size=12)
    return y, x


def test_nnls_weights_on_simplex() -> None:
    y, x = _toy_pre()
    weights, success = solve_ridge_simplex_nnls(y, x, 1e-3)
    assert success
    assert weights.shape == (x.shape[1],)
    assert np.all(weights >= -1e-12)
    assert np.isclose(weights.sum(), 1.0)


def test_solve_ridge_simplex_method_dispatch() -> None:
    y, x = _toy_pre()
    nnls_w, _ = solve_ridge_simplex(y, x, 0.01, method="nnls")
    slsqp_w, _ = solve_ridge_simplex(y, x, 0.01, method="slsqp")
    assert np.allclose(nnls_w, solve_ridge_simplex_nnls(y, x, 0.01)[0])
    assert np.allclose(slsqp_w, solve_ridge_simplex_slsqp(y, x, 0.01)[0])
    with pytest.raises(ValueError, match="Unknown ridge solver"):
        solve_ridge_simplex(y, x, 0.01, method="lbfgs")


def test_resolve_ridge_solver_env(monkeypatch) -> None:
    from analysis.regularized_synth import resolve_ridge_solver

    monkeypatch.delenv("MTA_RIDGE_SOLVER", raising=False)
    assert resolve_ridge_solver(None) == "nnls"
    monkeypatch.setenv("MTA_RIDGE_SOLVER", "slsqp")
    assert resolve_ridge_solver(None) == "slsqp"
    assert resolve_ridge_solver("nnls") == "nnls"


def test_loo_cv_selects_from_grid() -> None:
    y, x = _toy_pre()
    selected, scores = leave_one_month_out_cv(y, x, method="nnls")
    assert selected in set(scores["lambda"])
    assert bool(scores.loc[scores["lambda"].eq(selected), "selected"].iloc[0])
    assert scores["selected"].sum() == 1


def test_b60_ridge_path_figure_from_committed_monthly(tmp_path) -> None:
    from analysis.viz_demo import plot_part1_ridge_sc_paths_b60

    path = plot_part1_ridge_sc_paths_b60(live=False, out_dir=tmp_path)
    assert path.name == "part1_ridge_sc_paths_b60.png"
    assert path.exists() and path.stat().st_size > 0
