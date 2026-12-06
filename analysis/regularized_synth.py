"""Ridge-on-simplex synthetic-control sensitivity for Part 1 speed effects."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from analysis.config import PROCESSED_DIR, RAW_DIR, REPORT_DIR, TREATED_UNITS
from analysis.estimate_part1 import (
    PILOT_END,
    PILOT_START,
    PRE_END,
    PRE_START,
    build_stop_sets,
    fetch_historical_route_stops,
    freeze_donor_pool,
    load_primary_panel,
)
from analysis.socrata import CachedSocrataClient

# Candidate λ / ν values; selected by pre-period LOO CV only (no pilot outcomes).
LAMBDA_GRID = np.array(
    [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
)

# Default solver: professor NNLS form (≡ simplex ridge). SLSQP kept as fallback
# via env MTA_RIDGE_SOLVER=slsqp or CLI --solver slsqp.
_ALLOWED_RIDGE_SOLVERS = frozenset({"nnls", "slsqp"})


def resolve_ridge_solver(method: str | None = None) -> str:
    """Pick ridge solver: explicit arg > MTA_RIDGE_SOLVER env > nnls default."""
    if method is None:
        method = os.environ.get("MTA_RIDGE_SOLVER", "nnls")
    method = str(method).strip().lower()
    if method not in _ALLOWED_RIDGE_SOLVERS:
        raise ValueError(
            f"Unknown ridge solver {method!r}; use 'nnls' or 'slsqp' "
            "(env MTA_RIDGE_SOLVER)."
        )
    return method


DEFAULT_RIDGE_SOLVER = resolve_ridge_solver()


@dataclass
class RidgeFit:
    """Container for one ridge-on-simplex synthetic-control fit."""
    weights: np.ndarray
    optimizer_success: bool
    pre_rmspe: float
    pre_rmspe_pct: float
    pilot_effect_pct: float
    monthly: pd.DataFrame


def _ridge_design(y: np.ndarray, x: np.ndarray, penalty: float) -> np.ndarray:
    """Build C = [(X − y 1ᵀ)/√T; √ν I] for the NNLS ridge formulation."""
    observations = len(y)
    centered = (x - y[:, None]) / np.sqrt(observations)
    if penalty <= 0:
        return centered
    ridge_block = np.sqrt(penalty) * np.eye(x.shape[1])
    return np.vstack([centered, ridge_block])


def solve_ridge_simplex_nnls(
    y: np.ndarray, x: np.ndarray, penalty: float
) -> tuple[np.ndarray, bool]:
    """NNLS ≡ simplex ridge: soft sum-to-one then renormalize.

    Solves min_{v≥0} ‖Cv‖² + (1ᵀv − 1)² via nnls on stacked [C; 1ᵀ] vs [0; 1],
    then returns w = v / sum(v). Same objective as ridge-on-simplex for fixed ν.
    """
    donor_count = x.shape[1]
    design = _ridge_design(y, x, penalty)
    stacked = np.vstack([design, np.ones((1, donor_count))])
    target = np.zeros(stacked.shape[0])
    target[-1] = 1.0
    coefficients, _residual = nnls(stacked, target)
    total = float(coefficients.sum())
    if total <= 0:
        weights = np.repeat(1.0 / donor_count, donor_count)
        return weights, False
    return coefficients / total, True


def solve_ridge_simplex_slsqp(
    y: np.ndarray, x: np.ndarray, penalty: float
) -> tuple[np.ndarray, bool]:
    """Legacy SLSQP ridge-on-simplex (kept for timing / equivalence checks)."""
    donor_count = x.shape[1]
    initial = np.repeat(1 / donor_count, donor_count)
    observations = len(y)

    def objective(weights: np.ndarray) -> float:
        residual = y - x @ weights
        return float(
            residual @ residual / observations + penalty * (weights @ weights)
        )

    def gradient(weights: np.ndarray) -> np.ndarray:
        return (
            2 * x.T @ (x @ weights - y) / observations
            + 2 * penalty * weights
        )

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * donor_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 3_000, "ftol": 1e-11},
    )
    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    return weights, bool(result.success)


def solve_ridge_simplex(
    y: np.ndarray,
    x: np.ndarray,
    penalty: float,
    method: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Minimize mean squared error plus L2 weight penalty on the simplex."""
    method = resolve_ridge_solver(method)
    if method == "nnls":
        return solve_ridge_simplex_nnls(y, x, penalty)
    return solve_ridge_simplex_slsqp(y, x, penalty)


def leave_one_month_out_cv(
    y: np.ndarray,
    x: np.ndarray,
    method: str | None = None,
) -> tuple[float, pd.DataFrame]:
    """Choose λ on pre months only; folds never see pilot/post outcomes."""
    method = resolve_ridge_solver(method)
    records: list[dict[str, float]] = []
    for penalty in LAMBDA_GRID:
        squared_errors: list[float] = []
        for held_out in range(len(y)):
            training = np.arange(len(y)) != held_out
            weights, success = solve_ridge_simplex(
                y[training], x[training], float(penalty), method=method
            )
            if not success:
                raise RuntimeError(
                    f"Ridge optimizer failed for lambda={penalty}, fold={held_out}"
                )
            prediction = float(x[held_out] @ weights)
            squared_errors.append((float(y[held_out]) - prediction) ** 2)
        errors = np.asarray(squared_errors)
        records.append(
            {
                "lambda": float(penalty),
                "cv_mse": float(errors.mean()),
                "cv_rmse": float(np.sqrt(errors.mean())),
                "cv_se": float(errors.std(ddof=1) / np.sqrt(len(errors))),
            }
        )
    scores = pd.DataFrame(records)
    best = scores.loc[scores["cv_mse"].idxmin()]
    # One-standard-error rule: prefer the largest (most stable) penalty whose
    # error is statistically indistinguishable from the minimum CV error.
    threshold = best["cv_mse"] + best["cv_se"]
    selected = float(scores.loc[scores["cv_mse"].le(threshold), "lambda"].max())
    scores["selected"] = scores["lambda"].eq(selected)
    return selected, scores


def fit_ridge(
    primary: pd.DataFrame,
    treated: str,
    donors: list[str],
    penalty: float,
    method: str | None = None,
) -> RidgeFit:
    """Refit ridge weights on the full pre window at the CV-selected λ."""
    method = resolve_ridge_solver(method)
    values = primary.pivot(
        index="month", columns="route_unit", values="average_speed_mph"
    )[[treated, *donors]].sort_index()
    pre = values.index.to_series().between(PRE_START, PRE_END)
    pre &= values[treated].notna()
    y_pre = values.loc[pre, treated].to_numpy(dtype=float)
    x_pre = values.loc[pre, donors].to_numpy(dtype=float)
    weights, success = solve_ridge_simplex(y_pre, x_pre, penalty, method=method)
    synthetic = values[donors].to_numpy(dtype=float) @ weights
    monthly = pd.DataFrame(
        {
            "month": values.index,
            "treated_route": treated,
            "actual": values[treated].to_numpy(dtype=float),
            "synthetic_regularized": synthetic,
        }
    )
    monthly["gap"] = monthly["actual"] - monthly["synthetic_regularized"]
    monthly["gap_pct"] = (
        100 * monthly["gap"] / monthly["synthetic_regularized"]
    )
    pre_gap = monthly.loc[
        monthly["month"].between(PRE_START, PRE_END), "gap"
    ].dropna()
    pre_rmspe = float(np.sqrt(np.mean(pre_gap**2)))
    pre_mean = float(
        monthly.loc[
            monthly["month"].between(PRE_START, PRE_END), "actual"
        ].mean()
    )
    pilot = monthly["month"].between(PILOT_START, PILOT_END)
    pilot_effect = 100 * (
        monthly.loc[pilot, "actual"].mean()
        - monthly.loc[pilot, "synthetic_regularized"].mean()
    ) / monthly.loc[pilot, "synthetic_regularized"].mean()
    return RidgeFit(
        weights=weights,
        optimizer_success=success,
        pre_rmspe=pre_rmspe,
        pre_rmspe_pct=100 * pre_rmspe / pre_mean,
        pilot_effect_pct=float(pilot_effect),
        monthly=monthly,
    )


def write_report(comparison: pd.DataFrame) -> None:
    """Emit numeric ridge-vs-baseline sensitivity table only."""
    lines = [
        "# Ridge synthetic-control sensitivity (numeric summary)",
        "",
        "| route | baseline_effect_pct | ridge_effect_pct | lambda | hard_rule_donors | effective_donors | max_weight | ridge_pre_rmspe_pct |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison.sort_values("treated_route").itertuples():
        lines.append(
            f"| {row.treated_route} | {row.baseline_effect_pct:+.2f} | "
            f"{row.ridge_effect_pct:+.2f} | {row.selected_lambda:g} | "
            f"{row.hard_rule_donors} | {row.effective_donors:.1f} | "
            f"{row.max_weight:.3f} | {row.ridge_pre_rmspe_pct:.2f} |"
        )
    lines.append("")
    (REPORT_DIR / "REGULARIZED_SYNTH_RESULTS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_regularized_placebos(
    primary: pd.DataFrame,
    donor_pool: pd.DataFrame,
    comparison: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """In-space placebos on hard-rule donors at each route's CV-selected λ."""
    records: list[dict[str, float | str | bool]] = []
    indexed = comparison.set_index("treated_route")
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["passes_hard_rules"],
            "donor_route",
        ].tolist()
        penalty = float(indexed.loc[treated, "selected_lambda"])
        real_effect = float(indexed.loc[treated, "ridge_effect_pct"])
        real_rmspe = float(indexed.loc[treated, "ridge_pre_rmspe"])
        for placebo in donors:
            placebo_donors = [donor for donor in donors if donor != placebo]
            fit = fit_ridge(primary, placebo, placebo_donors, penalty)
            valid_fit = fit.pre_rmspe <= max(5 * real_rmspe, 0.25)
            records.append(
                {
                    "treated_route": treated,
                    "placebo_route": placebo,
                    "selected_lambda": penalty,
                    "placebo_effect_pct": fit.pilot_effect_pct,
                    "placebo_pre_rmspe": fit.pre_rmspe,
                    "passes_fit_filter": valid_fit,
                    "real_regularized_effect_pct": real_effect,
                    "as_extreme_as_real": abs(fit.pilot_effect_pct)
                    >= abs(real_effect),
                }
            )
    placebos = pd.DataFrame(records)
    pvalue_rows: list[dict[str, float | int | str]] = []
    for treated, group in placebos.groupby("treated_route"):
        valid = group[group["passes_fit_filter"]]
        extreme = int(valid["as_extreme_as_real"].sum())
        pvalue_rows.append(
            {
                "treated_route": treated,
                "regularized_effect_pct": float(
                    valid["real_regularized_effect_pct"].iloc[0]
                ),
                "valid_placebos": len(valid),
                "extreme_placebos": extreme,
                "regularized_placebo_pvalue": (1 + extreme) / (1 + len(valid)),
            }
        )
    return placebos, pd.DataFrame(pvalue_rows)


def main() -> None:
    # Uses passes_hard_rules donors (broader than classical top-20 selected_final).
    parser = argparse.ArgumentParser(
        description="Run cross-validated ridge synthetic controls"
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--solver",
        choices=sorted(_ALLOWED_RIDGE_SOLVERS),
        default=None,
        help="Ridge weight solver (default nnls; or set MTA_RIDGE_SOLVER=slsqp)",
    )
    args = parser.parse_args()
    solver = resolve_ridge_solver(args.solver)
    print(f"ridge solver: {solver}")
    primary = load_primary_panel(PROCESSED_DIR / "route_month_period_panel.csv")
    with CachedSocrataClient(RAW_DIR) as client:
        stop_rows = fetch_historical_route_stops(client, refresh=args.refresh)
    donor_pool = freeze_donor_pool(primary, build_stop_sets(stop_rows))
    baseline = pd.read_csv(PROCESSED_DIR / "part1_synthetic_summary.csv")
    baseline = baseline[
        baseline["outcome"].eq("average_speed_mph")
    ].set_index("treated_route")

    comparisons: list[dict[str, float | int | str | bool]] = []
    weight_frames: list[pd.DataFrame] = []
    monthly_frames: list[pd.DataFrame] = []
    cv_frames: list[pd.DataFrame] = []
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["passes_hard_rules"],
            "donor_route",
        ].tolist()
        values = primary.pivot(
            index="month", columns="route_unit", values="average_speed_mph"
        )[[treated, *donors]].sort_index()
        pre = values.index.to_series().between(PRE_START, PRE_END)
        pre &= values[treated].notna()
        y_pre = values.loc[pre, treated].to_numpy(dtype=float)
        x_pre = values.loc[pre, donors].to_numpy(dtype=float)
        penalty, cv_scores = leave_one_month_out_cv(y_pre, x_pre, method=solver)
        fit = fit_ridge(primary, treated, donors, penalty, method=solver)
        effective_donors = 1 / float(fit.weights @ fit.weights)
        comparisons.append(
            {
                "treated_route": treated,
                "baseline_effect_pct": float(
                    baseline.loc[treated, "pilot_effect_pct"]
                ),
                "ridge_effect_pct": fit.pilot_effect_pct,
                "effect_difference_pct_points": fit.pilot_effect_pct
                - float(baseline.loc[treated, "pilot_effect_pct"]),
                "selected_lambda": penalty,
                "hard_rule_donors": len(donors),
                "positive_weight_donors": int((fit.weights > 1e-6).sum()),
                "effective_donors": effective_donors,
                "max_weight": float(fit.weights.max()),
                "ridge_pre_rmspe": fit.pre_rmspe,
                "ridge_pre_rmspe_pct": fit.pre_rmspe_pct,
                "optimizer_success": fit.optimizer_success,
            }
        )
        weight_frames.append(
            pd.DataFrame(
                {
                    "treated_route": treated,
                    "donor_route": donors,
                    "weight": fit.weights,
                    "selected_lambda": penalty,
                }
            )
        )
        monthly_frames.append(fit.monthly)
        cv_scores.insert(0, "treated_route", treated)
        cv_frames.append(cv_scores)

    comparison = pd.DataFrame(comparisons)
    placebos, placebo_summary = run_regularized_placebos(
        primary, donor_pool, comparison
    )
    comparison = comparison.merge(placebo_summary, on="treated_route", how="left")
    comparison.to_csv(
        PROCESSED_DIR / "regularized_synth_comparison.csv", index=False
    )
    placebos.to_csv(
        PROCESSED_DIR / "regularized_synth_placebos.csv", index=False
    )
    pd.concat(weight_frames, ignore_index=True).to_csv(
        PROCESSED_DIR / "regularized_synth_weights.csv", index=False
    )
    pd.concat(monthly_frames, ignore_index=True).to_csv(
        PROCESSED_DIR / "regularized_synth_monthly.csv", index=False
    )
    pd.concat(cv_frames, ignore_index=True).to_csv(
        PROCESSED_DIR / "regularized_synth_cv.csv", index=False
    )
    write_report(comparison)
    diagnostics = {
        "all_optimizers_succeeded": bool(comparison["optimizer_success"].all()),
        "lambda_selection_uses_pilot_data": False,
        "reliability_outcomes_included": False,
    }
    (REPORT_DIR / "regularized_synth_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
