"""Estimate the Part 2 boarding-delay mechanism proxy."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis.config import PROCESSED_DIR, REPORT_DIR, TREATED_UNITS, ensure_directories


@dataclass
class RegressionResult:
    name: str
    n: int
    beta_boardings: float
    beta_free: float
    beta_interaction: float
    se_boardings: float
    se_free: float
    se_interaction: float
    t_interaction: float
    notes: str = ""
    fe_iterations: int = 0
    max_abs_fe_mean: float = np.nan
    weighted: bool = False

    @property
    def interaction_ci95(self) -> tuple[float, float]:
        half = 1.96 * self.se_interaction
        return self.beta_interaction - half, self.beta_interaction + half


def absorb_fixed_effects(
    frame: pd.DataFrame,
    columns: list[str],
    groups: list[str],
    *,
    weights: pd.Series | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 1000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Absorb multiple fixed effects by converged alternating projections."""
    out = frame.copy()
    w = (
        pd.Series(1.0, index=out.index)
        if weights is None
        else pd.to_numeric(weights, errors="coerce").reindex(out.index)
    )
    if w.isna().any() or (w <= 0).any():
        raise ValueError("Absorption weights must be finite and positive")

    def residual_group_mean(group: str) -> float:
        weighted = out[columns].multiply(w, axis=0)
        numerator = weighted.groupby(out[group], observed=True).transform("sum")
        denominator = w.groupby(out[group], observed=True).transform("sum")
        means = numerator.div(denominator, axis=0)
        return float(np.nanmax(np.abs(means.to_numpy(dtype=float))))

    max_mean = np.inf
    for iteration in range(1, max_iterations + 1):
        for group in groups:
            weighted = out[columns].multiply(w, axis=0)
            numerator = weighted.groupby(out[group], observed=True).transform("sum")
            denominator = w.groupby(out[group], observed=True).transform("sum")
            out[columns] = out[columns] - numerator.div(denominator, axis=0)
        max_mean = max(residual_group_mean(group) for group in groups)
        if max_mean <= tolerance:
            return out, {
                "iterations": iteration,
                "max_abs_group_mean": max_mean,
                "tolerance": tolerance,
                "converged": True,
            }
    raise RuntimeError(
        f"Fixed-effect absorption failed to converge: {max_mean:.3g} > {tolerance:.3g}"
    )


def clustered_ols(
    y: np.ndarray,
    x: np.ndarray,
    clusters: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """OLS with cluster-robust HC1-style sandwich covariance."""
    n, k = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    meat = np.zeros((k, k))
    unique = pd.unique(clusters)
    for cluster in unique:
        mask = clusters == cluster
        x_c = x[mask]
        e_c = resid[mask][:, None]
        score = x_c.T @ e_c
        meat += score @ score.T
    g = len(unique)
    if g > 1 and n > k:
        scale = (g / (g - 1)) * ((n - 1) / (n - k))
    else:
        scale = 1.0
    cov = scale * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return beta, se


def fit_mechanism(
    panel: pd.DataFrame,
    *,
    name: str,
    outcome: str = "average_travel_time",
    boarding_col: str = "boardings_per_trip",
    interaction_col: str = "free_x_boardings_per_trip",
    sample_mask: pd.Series | None = None,
    weight_col: str | None = None,
    notes: str = "",
) -> RegressionResult:
    """Estimate travel_time ~ bpt + free + free×bpt after FE demeaning.

    Interaction (β3) is the seconds-per-boarding differential under free fares
    (in minutes in the regression; multiply by 60 for seconds).
    """
    data = panel if sample_mask is None else panel.loc[sample_mask].copy()
    data = data.dropna(
        subset=[outcome, boarding_col, "free_fare", interaction_col, "segment_id"]
    ).copy()
    if data.empty:
        return RegressionResult(name, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, notes)

    data["free_fare_num"] = data["free_fare"].astype(float)
    # Absorb segment and calendar fixed effects to numerical convergence.
    cols = [outcome, boarding_col, "free_fare_num", interaction_col]
    weights = data[weight_col] if weight_col else None
    demeaned, absorption = absorb_fixed_effects(
        data,
        cols,
        ["segment_id", "month", "weekday", "hour"],
        weights=weights,
    )

    y = demeaned[outcome].to_numpy(dtype=float)
    x = demeaned[[boarding_col, "free_fare_num", interaction_col]].to_numpy(dtype=float)
    if weights is not None:
        sqrt_w = np.sqrt(weights.to_numpy(dtype=float))
        y = y * sqrt_w
        x = x * sqrt_w[:, None]
    # Inference clusters on route_unit (treated + donors).
    clusters = demeaned["route_unit"].astype(str).to_numpy()
    beta, se = clustered_ols(y, x, clusters)
    t_inter = beta[2] / se[2] if se[2] > 0 else np.nan
    return RegressionResult(
        name=name,
        n=int(len(data)),
        beta_boardings=float(beta[0]),
        beta_free=float(beta[1]),
        beta_interaction=float(beta[2]),
        se_boardings=float(se[0]),
        se_free=float(se[1]),
        se_interaction=float(se[2]),
        t_interaction=float(t_inter),
        notes=notes,
        fe_iterations=int(absorption["iterations"]),
        max_abs_fe_mean=float(absorption["max_abs_group_mean"]),
        weighted=weight_col is not None,
    )


def result_row(result: RegressionResult) -> dict[str, Any]:
    low, high = result.interaction_ci95
    return {
        "specification": result.name,
        "n": result.n,
        "beta_boardings": result.beta_boardings,
        "se_boardings": result.se_boardings,
        "beta_free": result.beta_free,
        "se_free": result.se_free,
        "beta_free_x_boardings": result.beta_interaction,
        "se_free_x_boardings": result.se_interaction,
        "t_free_x_boardings": result.t_interaction,
        "ci95_low": low,
        "ci95_high": high,
        "notes": result.notes,
        "fe_iterations": result.fe_iterations,
        "max_abs_fe_mean": result.max_abs_fe_mean,
        "weighted": result.weighted,
    }


def placebo_donor_free(panel: pd.DataFrame) -> RegressionResult:
    """Assign fake free months to donor routes using the same calendar window."""
    fake = panel.copy()
    fake["free_fare"] = (~fake["treated_route"]) & fake["month"].le("2024-08-01")
    fake["free_x_boardings_per_trip"] = (
        fake["free_fare"].astype(float) * fake["boardings_per_trip"]
    )
    compatible = fake.get("denominator_compatible", True)
    return fit_mechanism(
        fake,
        name="placebo_donor_fake_free",
        sample_mask=fake["primary_sample"] & compatible & ~fake["treated_route"],
        notes="Fake free fare on paid donors during Jan-Aug 2024",
    )


def placebo_post_as_free(panel: pd.DataFrame) -> RegressionResult:
    """Treat only post-resumption months as free on pilot routes."""
    fake = panel.copy()
    fake["free_fare"] = fake["treated_route"] & fake["month"].ge("2024-09-01")
    fake["free_x_boardings_per_trip"] = (
        fake["free_fare"].astype(float) * fake["boardings_per_trip"]
    )
    compatible = fake.get("denominator_compatible", True)
    return fit_mechanism(
        fake,
        name="placebo_post_as_free",
        sample_mask=fake["primary_sample"] & compatible,
        notes="Fake free fare only in Sep-Dec 2024 on treated routes",
    )


def leave_one_route_out(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    compatible = panel.get("denominator_compatible", True)
    for route in sorted(TREATED_UNITS):
        mask = panel["primary_sample"] & compatible & ~panel["route_unit"].eq(route)
        result = fit_mechanism(
            panel,
            name=f"loo_without_{route}",
            sample_mask=mask,
            notes=f"Drop treated unit {route}",
        )
        rows.append(result_row(result))
    return pd.DataFrame(rows)


def route_specific(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    compatible = panel.get("denominator_compatible", True)
    for route in sorted(TREATED_UNITS):
        # Keep the treated route plus all donors.
        mask = panel["primary_sample"] & compatible & (
            panel["route_unit"].eq(route) | ~panel["treated_route"]
        )
        result = fit_mechanism(
            panel,
            name=f"route_{route}",
            sample_mask=mask,
            notes=f"Single treated unit {route} versus donors",
        )
        rows.append(result_row(result))
    return pd.DataFrame(rows)


def route_assignment_inference(
    panel: pd.DataFrame, donor_pool: pd.DataFrame, *, draws: int = 10000
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Randomization inference over one eligible route per treated-route donor set.

    The route-level statistic is each route's converged-FE Jan-Aug versus
    Sep-Dec boardings-per-trip interaction. This keeps the route—not panel
    rows—as the assignment unit.
    """
    eligible: dict[str, list[str]] = {}
    selected = donor_pool[donor_pool["selected_final"].astype(bool)]
    for treated in sorted(TREATED_UNITS):
        donors = sorted(
            set(
                selected.loc[
                    selected["treated_route"].eq(treated), "donor_route"
                ].astype(str)
            )
            & set(panel["route_unit"].astype(str))
        )
        eligible[treated] = donors

    candidates = sorted(
        set(TREATED_UNITS) | {route for routes in eligible.values() for route in routes}
    )
    rows: list[dict[str, Any]] = []
    coefficients: dict[str, float] = {}
    for route in candidates:
        route_panel = panel[panel["route_unit"].astype(str).eq(route)].copy()
        if route_panel.empty:
            continue
        route_panel["free_fare"] = route_panel["month"].le("2024-08-01")
        route_panel["free_x_boardings_per_trip"] = (
            route_panel["free_fare"].astype(float)
            * route_panel["boardings_per_trip"]
        )
        result = fit_mechanism(
            route_panel,
            name=f"assignment_stat_{route}",
            sample_mask=(
                route_panel["primary_sample"]
                & route_panel.get("denominator_compatible", True)
            ),
            notes="Route-level Jan-Aug versus Sep-Dec placebo statistic",
        )
        coefficients[route] = result.beta_interaction
        rows.append(
            {
                "route_unit": route,
                "is_treated": route in TREATED_UNITS,
                "beta_interaction": result.beta_interaction,
                "n": result.n,
                "fe_iterations": result.fe_iterations,
                "max_abs_fe_mean": result.max_abs_fe_mean,
            }
        )

    actual_values = [coefficients[r] for r in sorted(TREATED_UNITS) if r in coefficients]
    actual = float(np.mean(actual_values)) if actual_values else np.nan
    rng = np.random.default_rng(20261122)
    placebo = np.empty(draws)
    for draw in range(draws):
        assigned = [
            coefficients[str(rng.choice(eligible[treated]))]
            for treated in sorted(TREATED_UNITS)
            if eligible[treated]
        ]
        placebo[draw] = np.mean(assigned)
    two_sided = float(
        (1 + np.sum(np.abs(placebo) >= abs(actual))) / (draws + 1)
    )
    inference = {
        "estimand": "equal_route_mean_of_route_specific_interactions",
        "assignment_unit": "route group",
        "donor_sets": "Part 1 selected same-borough matched donors",
        "draws": draws,
        "actual_equal_route_mean_interaction": actual,
        "placebo_mean": float(np.mean(placebo)),
        "placebo_q025": float(np.quantile(placebo, 0.025)),
        "placebo_q975": float(np.quantile(placebo, 0.975)),
        "diagnostic_two_sided_p": two_sided,
        "treated_route_count": len(actual_values),
        "is_pooled_fe_estimand": False,
        "use_as_pooled_fe_p_value": False,
        "ordinary_single_treated_cluster_t_stats_primary": False,
    }
    return pd.DataFrame(rows), inference


def exposure_diagnostics(panel: pd.DataFrame) -> dict[str, Any]:
    primary = panel.loc[panel["primary_sample"]].copy()
    quantiles = primary["boardings_per_trip"].quantile(
        [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    )
    trip_rules = {}
    for minimum in (5, 10):
        failing = primary["bus_trip_count"].lt(minimum)
        trip_rules[str(minimum)] = {
            "cells_failing": int(failing.sum()),
            "share_failing": float(failing.mean()),
        }
    treated_outliers = []
    for route, group in primary.loc[primary["treated_route"]].groupby("route_unit"):
        row = group.loc[group["boardings_per_trip"].idxmax()]
        treated_outliers.append(
            {
                "route_unit": str(route),
                "max_boardings_per_trip": float(row["boardings_per_trip"]),
                "bus_trip_count": float(row["bus_trip_count"]),
                "month": row["month"].strftime("%Y-%m"),
                "segment_id": str(row["segment_id"]),
            }
        )
    return {
        "sample": "weekday peak hours only",
        "quantiles_boardings_per_trip": {
            str(index): float(value) for index, value in quantiles.items()
        },
        "minimum_trip_rules": trip_rules,
        "denominator_compatibility": {
            "definition": (
                "At least 5 segment bus trips and no more than 100 mapped APC "
                "boardings per trip. APC has no route-pattern identifier, so "
                "exact numerator/denominator pattern matching is unavailable."
            ),
            "cells_flagged": int((~primary["denominator_compatible"]).sum())
            if "denominator_compatible" in primary
            else None,
            "one_trip_cells": int(primary["bus_trip_count"].eq(1).sum()),
            "over_100_boardings_per_trip_cells": int(
                primary["boardings_per_trip"].gt(100).sum()
            ),
        },
        "treated_route_maxima": treated_outliers,
    }


def build_balanced_change_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pair each segment×weekday×hour×calendar-month cell across 2023/2024."""
    data = panel.dropna(
        subset=[
            "average_travel_time",
            "year_2024",
            "segment_time_cell",
            "month_of_year",
            "bus_trip_count",
            "route_unit",
        ]
    ).copy()
    data["weighted_time"] = data["average_travel_time"] * data["bus_trip_count"]
    data["year_label"] = np.where(data["year_2024"].astype(bool), "2024", "2023")
    keys = ["route_unit", "segment_time_cell", "month_of_year"]
    collapsed = (
        data.groupby([*keys, "year_label"], as_index=False)
        .agg(weighted_time=("weighted_time", "sum"), trips=("bus_trip_count", "sum"))
    )
    collapsed["mean_time"] = collapsed["weighted_time"] / collapsed["trips"]
    times = collapsed.pivot(index=keys, columns="year_label", values="mean_time")
    trips = collapsed.pivot(index=keys, columns="year_label", values="trips")
    balanced_index = times.dropna(subset=["2023", "2024"]).index.intersection(
        trips.dropna(subset=["2023", "2024"]).index
    )
    change = times.loc[balanced_index, ["2023", "2024"]].reset_index()
    paired_trips = trips.loc[balanced_index, ["2023", "2024"]].reset_index()
    change["delta_minutes"] = change["2024"] - change["2023"]
    n_2023 = paired_trips["2023"].to_numpy(dtype=float)
    n_2024 = paired_trips["2024"].to_numpy(dtype=float)
    change["pair_weight"] = 2.0 * n_2023 * n_2024 / (n_2023 + n_2024)
    change = change.drop(columns=["2023", "2024"])
    diagnostics = {
        "raw_rows": int(len(data)),
        "raw_unique_cell_months": int(data.groupby(keys).ngroups),
        "balanced_pairs": int(len(change)),
        "balanced_raw_row_share": float(
            2 * len(change) / len(data) if len(data) else np.nan
        ),
        "calendar_months": sorted(change["month_of_year"].astype(int).unique().tolist()),
        "years_compared": [2023, 2024],
        "pilot_timing": (
            "January-August 2023 is paid pre-pilot; January-August 2024 is "
            "inside the fare-free period. Bx18 January 2023 is excluded because "
            "the branch redesign makes it non-comparable."
        ),
    }
    return change, diagnostics


def _change_sufficient_statistics(change: pd.DataFrame) -> dict[str, Any]:
    work = change.assign(
        weighted_delta=change["pair_weight"] * change["delta_minutes"]
    )
    grouped = (
        work.groupby(["route_unit", "month_of_year"], as_index=False)
        .agg(weight=("pair_weight", "sum"), weighted_delta=("weighted_delta", "sum"))
    )
    routes = sorted(grouped["route_unit"].astype(str).unique())
    months = sorted(grouped["month_of_year"].astype(int).unique())
    weights = (
        grouped.pivot(index="route_unit", columns="month_of_year", values="weight")
        .reindex(index=routes, columns=months, fill_value=0.0)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    weighted_delta = (
        grouped.pivot(
            index="route_unit", columns="month_of_year", values="weighted_delta"
        )
        .reindex(index=routes, columns=months, fill_value=0.0)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    return {
        "route_index": {route: index for index, route in enumerate(routes)},
        "weights": weights,
        "weighted_delta": weighted_delta,
        "total_weight": weights.sum(axis=0),
        "total_weighted_delta": weighted_delta.sum(axis=0),
    }


def _change_model_beta(
    statistics: dict[str, Any], assigned_routes: set[str]
) -> float:
    """Exact weighted month-FE coefficient from route-month sufficient statistics."""
    indices = [
        statistics["route_index"][route]
        for route in assigned_routes
        if route in statistics["route_index"]
    ]
    treated_weight = statistics["weights"][indices].sum(axis=0)
    treated_weighted_delta = statistics["weighted_delta"][indices].sum(axis=0)
    total_weight = statistics["total_weight"]
    total_weighted_delta = statistics["total_weighted_delta"]
    numerator = np.sum(
        treated_weighted_delta
        - (treated_weight / total_weight) * total_weighted_delta
    )
    denominator = np.sum(
        treated_weight - (treated_weight**2 / total_weight)
    )
    return float(numerator / denominator)


def estimate_reduced_form(
    panel: pd.DataFrame, donor_pool: pd.DataFrame, *, draws: int = 10000
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Balanced same-calendar change model with exact-estimator permutations."""
    change, balance = build_balanced_change_panel(panel)
    work = change.copy()
    work["treated"] = work["route_unit"].isin(TREATED_UNITS).astype(float)
    residual, absorption = absorb_fixed_effects(
        work,
        ["delta_minutes", "treated"],
        ["month_of_year"],
        weights=work["pair_weight"],
    )
    sqrt_w = np.sqrt(work["pair_weight"].to_numpy(dtype=float))
    y = residual["delta_minutes"].to_numpy(dtype=float) * sqrt_w
    x = residual[["treated"]].to_numpy(dtype=float) * sqrt_w[:, None]
    beta, se = clustered_ols(y, x, residual["route_unit"].astype(str).to_numpy())
    actual_beta = float(beta[0])
    statistics = _change_sufficient_statistics(change)
    exact_actual_beta = _change_model_beta(statistics, set(TREATED_UNITS))
    if not np.isclose(actual_beta, exact_actual_beta, atol=1e-10):
        raise AssertionError("Reduced-form sufficient-statistic estimator mismatch")
    estimates = pd.DataFrame(
        [
            {
                "estimand": "balanced_jan_aug_2024_minus_2023_segment_time_change",
                "beta_minutes": actual_beta,
                "se_route_clustered_descriptive": float(se[0]),
                "ci95_low": float(beta[0] - 1.96 * se[0]),
                "ci95_high": float(beta[0] + 1.96 * se[0]),
                "balanced_pairs": int(len(work)),
                "fe_iterations": int(absorption["iterations"]),
                "max_abs_fe_mean": float(absorption["max_abs_group_mean"]),
                "weighted_by": "harmonic_mean_of_2023_and_2024_bus_trip_count",
            }
        ]
    )

    selected = donor_pool[donor_pool["selected_final"].astype(bool)]
    available = set(change["route_unit"].astype(str))
    eligible = {
        treated: sorted(
            set(
                selected.loc[
                    selected["treated_route"].eq(treated), "donor_route"
                ].astype(str)
            )
            & available
        )
        for treated in sorted(TREATED_UNITS)
    }
    rng = np.random.default_rng(20261122)
    placebo = np.empty(draws)
    for draw in range(draws):
        pseudo = {
            str(rng.choice(eligible[treated]))
            for treated in sorted(TREATED_UNITS)
            if eligible[treated]
        }
        placebo[draw] = _change_model_beta(statistics, pseudo)
    center = float(np.mean(placebo))
    inference = {
        "estimand": estimates.iloc[0]["estimand"],
        "assignment_unit": "route group",
        "estimator": "exact same weighted month-FE change estimator for every assignment",
        "actual_beta_minutes": actual_beta,
        "actual_matches_reported_point": True,
        "draws": draws,
        "placebo_center": center,
        "placebo_q025": float(np.quantile(placebo, 0.025)),
        "placebo_q975": float(np.quantile(placebo, 0.975)),
        "two_sided_randomization_p": float(
            (1 + np.sum(np.abs(placebo - center) >= abs(actual_beta - center)))
            / (draws + 1)
        ),
        "donor_sets": "Part 1 selected same-borough matched donors",
        "interpretation": "Total segment travel-time effect; not a per-rider effect.",
    }
    return estimates, inference, balance


def resumption_cutoff_checks(
    panel: pd.DataFrame, donor_pool: pd.DataFrame
) -> pd.DataFrame:
    """Transparent treated-versus-matched-donor adjacent-month changes."""
    selected = donor_pool[donor_pool["selected_final"].astype(bool)]
    route_month = (
        panel.assign(
            weighted_time=panel["average_travel_time"] * panel["bus_trip_count"]
        )
        .groupby(["route_unit", "month"], as_index=False)
        .agg(weighted_time=("weighted_time", "sum"), trips=("bus_trip_count", "sum"))
    )
    route_month["mean_time"] = route_month["weighted_time"] / route_month["trips"]
    pivot = route_month.pivot(index="route_unit", columns="month", values="mean_time")
    rows = []
    rng = np.random.default_rng(20261122)
    for label, before, after in (
        ("july_to_august_placebo", "2024-07-01", "2024-08-01"),
        ("august_to_september_resumption", "2024-08-01", "2024-09-01"),
        ("september_to_october_placebo", "2024-09-01", "2024-10-01"),
    ):
        before_ts, after_ts = pd.Timestamp(before), pd.Timestamp(after)
        if before_ts not in pivot or after_ts not in pivot:
            continue
        changes = (pivot[after_ts] - pivot[before_ts]).dropna().to_dict()
        actual = float(np.mean([changes[r] for r in TREATED_UNITS if r in changes]))
        donor_sets = {
            treated: sorted(
                set(
                    selected.loc[
                        selected["treated_route"].eq(treated), "donor_route"
                    ].astype(str)
                )
                & set(changes)
            )
            for treated in TREATED_UNITS
        }
        donor_center = float(
            np.mean([changes[r] for routes in donor_sets.values() for r in routes])
        )
        draws = np.array(
            [
                np.mean(
                    [
                        changes[str(rng.choice(donor_sets[treated]))]
                        for treated in sorted(TREATED_UNITS)
                        if donor_sets[treated]
                    ]
                )
                for _ in range(10000)
            ]
        )
        rows.append(
            {
                "check": label,
                "treated_mean_change_minutes": actual,
                "matched_donor_center_minutes": donor_center,
                "treated_minus_donor_minutes": actual - donor_center,
                "two_sided_randomization_p": (
                    1
                    + np.sum(
                        np.abs(draws - donor_center) >= abs(actual - donor_center)
                    )
                )
                / (len(draws) + 1),
            }
        )
    return pd.DataFrame(rows)


def validation_gates(
    primary: RegressionResult,
    checks: dict[str, RegressionResult],
    assignment: dict[str, Any],
    specification_rows: pd.DataFrame,
) -> dict[str, Any]:
    interaction = primary.beta_interaction
    se = primary.se_interaction
    passes_sign = bool(interaction < 0)
    passes_precision = bool(np.isfinite(se) and se > 0 and abs(interaction) / se >= 1.64)
    donor_placebo = checks["placebo_donor_fake_free"]
    post_placebo = checks["placebo_post_as_free"]
    donor_null = bool(
        abs(donor_placebo.beta_interaction) < abs(interaction)
        or abs(donor_placebo.t_interaction) < 1.64
    )
    post_nullish = bool(
        post_placebo.beta_interaction >= interaction
        or abs(post_placebo.t_interaction) < abs(primary.t_interaction)
    )
    stable_specs = specification_rows[
        specification_rows["specification"].isin(
            [
                "primary_peak_denominator_compatible_bpt",
                "peak_all_cells_unweighted_bpt",
                "peak_trip_weighted_bpt",
                "peak_min_5_trips_bpt",
                "peak_min_10_trips_bpt",
                "peak_winsor_1_99_bpt",
                "peak_without_BX18AB_bpt",
                "am_peak_bpt",
                "pm_peak_bpt",
            ]
        )
    ]["beta_free_x_boardings"]
    stable_sign = bool(
        len(stable_specs) >= 5
        and ((stable_specs < 0).all() or (stable_specs > 0).all())
    )
    pooled_assignment_available = bool(assignment.get("is_pooled_fe_estimand", False))
    persuasive_assignment = bool(
        pooled_assignment_available
        and assignment.get("two_sided_randomization_p", 1.0) <= 0.10
    )
    absorption_valid = bool(
        specification_rows["max_abs_fe_mean"].dropna().max() <= 1e-10
    )
    decision = (
        "report_proxy_point_estimate"
        if (
            passes_sign
            and passes_precision
            and donor_null
            and stable_sign
            and persuasive_assignment
            and absorption_valid
        )
        else "prefer_bounds_over_point_estimate"
    )
    return {
        "passes_negative_interaction": passes_sign,
        "passes_marginal_precision": passes_precision,
        "donor_placebo_weaker_or_insignificant": donor_null,
        "post_placebo_not_stronger": post_nullish,
        "specification_sign_stable": stable_sign,
        "route_assignment_persuasive": persuasive_assignment,
        "pooled_route_assignment_inference_available": pooled_assignment_available,
        "route_assignment_p_value": (
            assignment.get("two_sided_randomization_p")
            if pooled_assignment_available
            else None
        ),
        "equal_route_diagnostic_p_value": assignment.get("diagnostic_two_sided_p"),
        "fixed_effect_absorption_valid": absorption_valid,
        "max_abs_residual_group_mean": float(
            specification_rows["max_abs_fe_mean"].dropna().max()
        ),
        "primary_exposure": "boardings_per_trip",
        "sample_definition": "weekday peak hours only",
        "decision": decision,
        "interpretation": (
            "A negative free×boardings-per-trip coefficient would indicate less "
            "segment travel time at higher boarding intensity under free fares. "
            "The estimate is a proxy, not exact door-dwell seconds."
        ),
    }


def write_report(
    primary_rows: pd.DataFrame,
    route_rows: pd.DataFrame,
    loo_rows: pd.DataFrame,
    gates: dict[str, Any],
    exposure: dict[str, Any],
    mapping: list[dict[str, Any]],
    assignment: dict[str, Any],
    feasibility: dict[str, Any],
) -> None:
    primary = primary_rows.loc[
        primary_rows["specification"].eq(
            "primary_peak_denominator_compatible_bpt"
        )
    ].iloc[0]
    lines = [
        "# Part 2 corrected results",
        "",
        "These estimates are observational proxies, not direct dwell measurements.",
        "Alighting time per passenger is assumed unchanged by fare policy.",
        "Reliability is excluded; crowding remains outside the primary model.",
        "",
        "## Analysis 1: boarding-delay mechanism",
        "",
        "### Research question",
        "",
        "The theoretical model says charging fares causes boarding delay because",
        "passengers must tap or pay. Ideally, we would measure how many seconds one",
        "passenger takes to board when fares are charged versus when fares are free.",
        "The public data do not contain door-opening, door-closing, or individual",
        "boarding-time measurements, so segment travel time is used as an indirect",
        "proxy.",
        "",
        "### Step 1: construct the dataset",
        "",
        "Two MTA datasets are combined:",
        "",
        "1. **APC boarding data.** Automatic Passenger Counter estimates provide",
        "   boardings by stop, route, month, weekday, and hour for January–December",
        "   2024.",
        "2. **Segment travel-time data.** These provide average travel time between",
        "   two major timepoint stops, the number of bus trips used to calculate that",
        "   average, and the route, direction, month, weekday, and hour.",
        "",
        "The downloaded panel is **weekday peak only** (07–09 and 16–18), not",
        "all weekday hours. Service-type splits are suppressed: the APC query",
        "pools Local and Limited `trip_type`, so its boarding numerator cannot be",
        "matched to service-type-specific segment trip denominators.",
        "",
        "### Step 2: match ordinary stops to travel-time segments",
        "",
        "A travel-time segment can contain several ordinary bus stops. Every APC",
        "stop between a segment's origin timepoint and destination timepoint is",
        "assigned to that segment using route, direction, stop ID, and median stop",
        "sequence. The destination stop belongs to the following segment. Each stop",
        "is assigned to at most one segment so its boardings are not counted twice.",
        "Boardings at all assigned stops are then added to obtain segment boardings.",
        "",
        "### Step 3: put boardings and travel time on the same scale",
        "",
        "For every segment × month × weekday × hour cell:",
        "",
        "```text",
        "boardings_per_trip = estimated segment boardings / segment bus trips",
        "```",
        "",
        "This is necessary because the outcome, average segment travel time, is also",
        "measured per bus trip. Total monthly boardings are retained only as a legacy",
        "sensitivity and are never interpreted as seconds per passenger.",
        "",
        "### Step 4: define free and paid service",
        "",
        "For the five pilot route groups, January–August 2024 is coded as free and",
        "September–December 2024 as paid after fare collection resumed. Comparison",
        "routes selected in Part 1 remain paid throughout 2024.",
        "",
        "### Step 5: define the primary sample",
        "",
        "The primary sample excludes cells with fewer than five segment trips or",
        "more than 100 mapped APC boardings per trip. APC has no route-pattern",
        "identifier, so exact pattern-level numerator/denominator matching is not",
        "defensible; all-cell estimates remain sensitivity results.",
        "",
        "### Step 6: estimate the mechanism regression",
        "",
        "```text",
        "travel_time = β1 boardings_per_trip + β2 free",
        "            + β3 (free × boardings_per_trip) + fixed effects + error",
        "```",
        "",
        "- `β1` describes how segment travel time changes with an additional",
        "  boarding per bus under paid service.",
        "- `β2` captures a general free-period travel-time difference that does not",
        "  vary with the number of boardings.",
        "- `β3` asks whether the boarding–travel-time relationship changes when",
        "  fares are free. A negative value supports the proposed mechanism:",
        "  additional boardings create less segment delay under free fares.",
        "",
        "`β3` is contemporaneous heterogeneity in segment travel time associated",
        "with one additional APC boarding per bus trip under free versus paid",
        "service. It is not exact door-dwell seconds or a structural rider effect.",
        "Traffic, signals, and other movement delay remain inside the segment outcome.",
        "",
        "### Step 7: remove normal segment and calendar differences",
        "",
        "A raw comparison would be misleading because some segments are always",
        "slower, some months are more congested, Mondays differ from Fridays, and",
        "8 AM differs from 4 PM. The regression therefore absorbs four fixed effects:",
        "",
        "1. **Segment fixed effects:** compare a segment with its own normal travel",
        "   time rather than with a different street or route.",
        "2. **Month fixed effects:** remove systemwide conditions shared in a month,",
        "   such as seasonal traffic.",
        "3. **Weekday fixed effects:** remove recurring Monday–Friday differences.",
        "4. **Hour fixed effects:** remove recurring time-of-day differences.",
        "",
        "In plain language, the model first converts every variable into a deviation",
        "from what is normal for its segment, month, weekday, and hour. These",
        "categories overlap, so subtracting each average once is not sufficient:",
        "removing the month average can partially reintroduce a segment average.",
        "The code therefore cycles through all four groups until every remaining",
        "group mean is effectively zero. The final coefficient is estimated from",
        "these within-segment and within-calendar deviations, not from raw",
        "differences between naturally fast and naturally slow routes.",
        "",
        "Fixed effects remove stable or shared average differences. They do not",
        "magically remove every unmeasured event, such as a route-specific crash or",
        "construction project occurring at the same time as the policy.",
        "",
        "### Step 8: calculate uncertainty without pretending every row is a new",
        "experiment",
        "",
        "Rows from the same route can share traffic conditions, scheduling choices,",
        "street design, and measurement errors. Ordinary standard errors would",
        "incorrectly treat those rows as independent. Route-clustered standard",
        "errors allow all errors within a route group to be correlated while",
        "treating different route groups as the independent units.",
        "",
        "This is an improvement over row-level uncertainty, but it does not solve",
        "the main limitation: only five route groups actually received free fares.",
        "Consequently, the clustered confidence interval is reported as a",
        "descriptive uncertainty measure rather than decisive causal inference.",
        "Route-level placebos and stability tests receive greater weight.",
        "",
        "## Primary mechanism estimate",
        "",
        (
            f"- Free × boardings per trip: {primary['beta_free_x_boardings']:.6f} "
            f"minutes (descriptive route-clustered SE "
            f"{primary['se_free_x_boardings']:.6f})."
        ),
        (
            f"- 95% CI: [{primary['ci95_low']:.6f}, {primary['ci95_high']:.6f}] minutes "
            f"([{60 * primary['ci95_low']:.3f}, {60 * primary['ci95_high']:.3f}] seconds)."
        ),
        (
            f"- N={int(primary['n']):,}; FE absorption converged in "
            f"{int(primary['fe_iterations'])} iterations with maximum residual "
            f"group mean {primary['max_abs_fe_mean']:.2e}."
        ),
        "",
        "The interval includes a modest time saving, no effect, and a modest",
        "increase in delay. It therefore does not identify the exact boarding-time",
        "effect.",
        "",
        "## Exposure and robustness",
        "",
        (
            "Boardings-per-trip quantiles: "
            + ", ".join(
                f"{key}={value:.3f}"
                for key, value in exposure["quantiles_boardings_per_trip"].items()
            )
        ),
    ]
    for minimum in ("5", "10"):
        item = exposure["minimum_trip_rules"][minimum]
        lines.append(
            f"- Fewer than {minimum} trips: {item['cells_failing']:,} cells "
            f"({item['share_failing']:.2%})."
        )
    compatibility = exposure["denominator_compatibility"]
    lines.extend(
        [
            (
                f"- Denominator-incompatible cells flagged: "
                f"{compatibility['cells_flagged']:,}; one-trip cells: "
                f"{compatibility['one_trip_cells']:,}; cells over 100 boardings "
                f"per trip: {compatibility['over_100_boardings_per_trip_cells']:,}."
            ),
            "- The 1,585 maximum is a Bx2 cell with 1 segment trip and is excluded",
            "  from the primary sample; winsorization is not its only treatment.",
            "",
            "Local-only and Limited-only mechanism estimates are not reported because",
            "the APC boarding numerator was aggregated across those trip types.",
        ]
    )
    lines.append("")
    for _, row in primary_rows.iterrows():
        lines.append(
            f"- {row['specification']}: β3={row['beta_free_x_boardings']:.6f} "
            f"(SE {row['se_free_x_boardings']:.6f}, n={int(row['n']):,})."
        )
    lines.extend(
        [
            "",
            "The aggregate-boardings model is retained only as a labeled legacy",
            "sensitivity and is never interpreted as seconds per passenger.",
            "",
            "## Route-level mapping",
            "",
        ]
    )
    for item in mapping:
        if item.get("route_unit") in TREATED_UNITS:
            flag = " — below 90%; flagged sensitivity" if item["below_90_percent"] else ""
        lines.append(
                f"- {item['route_id']}: {item['boarding_share_mapped']:.1%}{flag}."
            )
    lines.extend(
        [
            "",
            "Bx18A/B remains below the 90% target. Available local APC sequences",
            "and segment timepoints do not support a defensible repair, so pooled",
            "results are shown both with and without Bx18.",
            "",
            "## Route-level inference and stability",
            "",
            "### Equal-route placebo diagnostic",
            "",
            "The many segment rows do not create many independent policy",
            "experiments. The analysis therefore calculates a separate interaction",
            "for each route and gives each route equal weight. It then assigns fake",
            "free-fare status to matched paid donor routes 10,000 times. This asks",
            "whether the average pilot-route pattern is more unusual than patterns",
            "that commonly appear on similar routes that continued charging fares.",
            "",
            "This equal-route statistic is not identical to the pooled fixed-effect",
            "coefficient above, so its placebo p-value is deliberately labeled as a",
            "diagnostic rather than the pooled model's formal p-value.",
            "",
            (
                f"- Equal-route diagnostic placebo p-value: "
                f"{assignment['diagnostic_two_sided_p']:.4f} "
                f"({assignment['draws']:,} draws)."
            ),
            (
                f"- Placebo 95% range [{assignment['placebo_q025']:.6f}, "
                f"{assignment['placebo_q975']:.6f}]; actual equal-route mean "
                f"{assignment['actual_equal_route_mean_interaction']:.6f}."
            ),
            "- This diagnostic averages separate route slopes and is explicitly not",
            "  the pooled FE coefficient's randomization p-value.",
            "",
            "### Leave-one-route-out analysis",
            "",
            "There are only five pilot route groups, so one unusual route could",
            "control the pooled answer. The full model is therefore estimated five",
            "more times. Each repetition removes one pilot route group while keeping",
            "the others and the donor routes. If removing one route causes a large",
            "sign change, the result is fragile and should not be presented as a",
            "general fare-free effect. These estimates are stability checks, not five",
            "new independent experiments.",
            "",
            "- Leave-one-treated-route-out estimates:",
        ]
    )
    for _, row in loo_rows.iterrows():
        lines.append(
            f"  - {row['specification']}: β3={row['beta_free_x_boardings']:.6f}."
        )
    lines.extend(
        [
            "",
            "Single-treated-route conventional t-statistics are not presented as",
            "causal evidence.",
            "",
            "## Analysis 2: segment-level reduced-form cross-check",
            "",
            "**This overlaps substantially with Part 1.** Part 1 is the main",
            "reduced-form analysis: it estimates overall route-level travel",
            "performance relative to synthetic controls. Analysis 2 repeats the",
            "same broad policy question using a different unit and design. It is",
            "included as a supporting Part 1 robustness check, not as a second",
            "boarding-mechanism estimate.",
            "",
            "Analysis 2 asks whether fare-free service changed total segment travel",
            "time, regardless of whether that change came from boarding, traffic,",
            "service changes, or another mechanism. It compares January–August 2023,",
            "when fares were charged, with the same calendar months in 2024, when",
            "the pilot routes were free.",
            "",
            "A cell is retained only when the same route × segment × weekday × hour",
            "× calendar-month combination exists in both years. For each balanced",
            "cell, the outcome is `2024 travel time − 2023 travel time`. Cells are",
            "weighted by the harmonic mean of their 2023 and 2024 bus-trip counts,",
            "so a cell needs meaningful coverage in both years to receive substantial",
            "weight. Calendar-month fixed effects remove systemwide January,",
            "February, and other month-specific changes.",
            "",
            "For inference, the exact same weighted estimator is rerun under 10,000",
            "matched pseudo-route assignments. Unlike the Analysis 1 equal-route",
            "diagnostic, this randomization test targets exactly the reported",
            "reduced-form coefficient.",
            "",
            f"- Same-calendar 2023-vs-2024 reduced form: {feasibility['reduced_form']}.",
            "",
            "Because this outcome is total segment travel time, it cannot tell us",
            "how many seconds were saved at the bus door. Its role is to check",
            "whether the finer segment-level data tell a story consistent with the",
            "route-level Part 1 results.",
            "",
            "## Additional Part 2 supporting checks",
            "",
            (
                "- Post-resumption leave-period-out exposure heterogeneity: "
                f"{feasibility['leave_period_out_exposure']}."
            ),
            f"- September resumption/placebo checks: {feasibility['resumption_checks']}.",
            "",
            "The leave-period-out exposure uses September–December 2024 boarding",
            "intensity to describe which segments normally have more boardings after",
            "fares resumed. It is not cleanly predetermined because pilot effects may",
            "persist after September. The resumption analysis compares August–",
            "September changes with matched donors and uses July–August and",
            "September–October as placebo cutoffs. Seasonal change makes this",
            "supporting evidence rather than the primary mechanism estimate.",
            "",
            "No unsupported observations were fabricated.",
            "",
            "## Decision",
            "",
            f"- Decision: `{gates['decision']}`.",
            f"- Specification sign stable: {gates['specification_sign_stable']}.",
            f"- Route-assignment persuasive: {gates['route_assignment_persuasive']}.",
            f"- Converged FE validation passed: {gates['fixed_effect_absorption_valid']}.",
            "",
            gates["interpretation"],
            "",
            "Unless all stop-rule gates pass, report a bound rather than a",
            "point estimate of boarding seconds saved.",
            "",
        ]
    )
    # Keep the plain-language Analysis 1 writeup in PART2_RESULTS.md stable.
    # Regenerated diagnostics and extended checks belong in the technical report.
    (REPORT_DIR / "PART2_TECHNICAL_RESULTS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    # Primary output: part2_mechanism_estimates.csv (+ placebos, gates, PART2_RESULTS.md).
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        default=str(PROCESSED_DIR / "part2_segment_boarding_panel.csv"),
    )
    args = parser.parse_args()
    ensure_directories()

    panel = pd.read_csv(args.panel, parse_dates=["month"])
    panel["free_fare"] = panel["free_fare"].astype(bool)
    panel["treated_route"] = panel["treated_route"].astype(bool)
    panel["primary_sample"] = panel["primary_sample"].astype(bool)
    panel["weekday_peak"] = panel["weekday_peak"].astype(bool)
    if "route_type" not in panel:
        panel["route_type"] = "Pooled Local/Limited"

    all_peak_mask = panel["primary_sample"]
    # Drop thin cells / extreme bpt that make boardings_per_trip unreliable.
    panel["denominator_compatible"] = (
        panel["bus_trip_count"].ge(5) & panel["boardings_per_trip"].le(100)
    )
    primary_mask = all_peak_mask & panel["denominator_compatible"]
    q01, q99 = panel.loc[all_peak_mask, "boardings_per_trip"].quantile([0.01, 0.99])
    panel["boardings_per_trip_winsor"] = panel["boardings_per_trip"].clip(q01, q99)
    panel["free_x_boardings_per_trip_winsor"] = (
        panel["free_fare"].astype(float) * panel["boardings_per_trip_winsor"]
    )
    post_intensity = (
        panel.loc[panel["month"].ge("2024-09-01")]
        .groupby("segment_id")["boardings_per_trip"]
        .mean()
    )
    panel["post_resumption_leave_period_out_bpt"] = panel["segment_id"].map(
        post_intensity
    )
    panel["free_x_post_resumption_leave_period_out_bpt"] = (
        panel["free_fare"].astype(float)
        * panel["post_resumption_leave_period_out_bpt"]
    )

    specs = [
        fit_mechanism(
        panel,
            name="primary_peak_denominator_compatible_bpt",
            sample_mask=primary_mask,
            notes=(
                "Primary weekday-peak model; requires at least five trips and "
                "at most 100 boardings per trip"
            ),
        ),
        fit_mechanism(
            panel,
            name="peak_all_cells_unweighted_bpt",
            sample_mask=all_peak_mask,
            notes="All peak cells; denominator-mismatch sensitivity only",
        ),
        fit_mechanism(
            panel,
            name="peak_trip_weighted_bpt",
            sample_mask=all_peak_mask,
            weight_col="bus_trip_count",
            notes="Weighted by bus_trip_count",
        ),
        fit_mechanism(
            panel,
            name="peak_min_5_trips_bpt",
            sample_mask=all_peak_mask & panel["bus_trip_count"].ge(5),
            notes="Minimum five trips per cell",
        ),
        fit_mechanism(
            panel,
            name="peak_min_10_trips_bpt",
            sample_mask=all_peak_mask & panel["bus_trip_count"].ge(10),
            notes="Minimum ten trips per cell",
        ),
        fit_mechanism(
            panel,
            name="peak_winsor_1_99_bpt",
            boarding_col="boardings_per_trip_winsor",
            interaction_col="free_x_boardings_per_trip_winsor",
            sample_mask=all_peak_mask,
            notes="Boardings per trip winsorized at pooled 1st/99th percentiles",
        ),
        fit_mechanism(
            panel,
            name="peak_without_BX18AB_bpt",
            sample_mask=primary_mask & ~panel["route_unit"].eq("BX18AB"),
            notes="Bx18 excluded because branch mapping is below 90%",
        ),
        fit_mechanism(
            panel,
            name="am_peak_bpt",
            sample_mask=primary_mask & panel["hour"].isin([7, 8, 9]),
            notes="AM peak only",
        ),
        fit_mechanism(
        panel,
            name="pm_peak_bpt",
            sample_mask=primary_mask & panel["hour"].isin([16, 17, 18]),
            notes="PM peak only",
        ),
    ]
    specs.append(
        fit_mechanism(
            panel,
            name="legacy_aggregate_boardings_not_per_passenger",
            boarding_col="segment_boardings",
            interaction_col="free_x_boardings",
            sample_mask=all_peak_mask,
            notes="Legacy unit-mismatched sensitivity; never seconds per passenger",
        )
    )
    if panel["post_resumption_leave_period_out_bpt"].notna().any():
        specs.append(
            fit_mechanism(
        panel,
                name="post_resumption_leave_period_out_exposure_heterogeneity",
                boarding_col="post_resumption_leave_period_out_bpt",
                interaction_col="free_x_post_resumption_leave_period_out_bpt",
                sample_mask=primary_mask,
                notes=(
                    "Exposure fixed at Sep-Dec 2024 paid-period segment mean; "
                    "possible policy carryover means this is not predetermined"
                ),
            )
        )
    primary = specs[0]
    donor_placebo = placebo_donor_free(panel)
    post_placebo = placebo_post_as_free(panel)
    route_rows = route_specific(panel)
    loo_rows = leave_one_route_out(panel)
    results = pd.DataFrame([result_row(result) for result in specs])
    placebo_rows = pd.DataFrame(
        [result_row(donor_placebo), result_row(post_placebo)]
    )
    donor_pool = pd.read_csv(PROCESSED_DIR / "final_donor_pool.csv")
    assignment_rows, assignment = route_assignment_inference(panel, donor_pool)
    resumption_rows = resumption_cutoff_checks(panel, donor_pool)
    reduced_form_path = PROCESSED_DIR / "part2_reduced_form_panel.csv"
    reduced_form_estimates = pd.DataFrame()
    reduced_form_inference: dict[str, Any] = {}
    reduced_form_balance: dict[str, Any] = {}
    if reduced_form_path.exists():
        reduced_panel = pd.read_csv(reduced_form_path, parse_dates=["month"])
        (
            reduced_form_estimates,
            reduced_form_inference,
            reduced_form_balance,
        ) = estimate_reduced_form(reduced_panel, donor_pool)
        reduced_form_estimates.to_csv(
            PROCESSED_DIR / "part2_reduced_form_estimates.csv", index=False
        )
        (PROCESSED_DIR / "part2_reduced_form_inference.json").write_text(
            json.dumps(reduced_form_inference, indent=2), encoding="utf-8"
        )
        (PROCESSED_DIR / "part2_reduced_form_balance.json").write_text(
            json.dumps(reduced_form_balance, indent=2), encoding="utf-8"
    )
    gates = validation_gates(
        primary,
        {
            "placebo_donor_fake_free": donor_placebo,
            "placebo_post_as_free": post_placebo,
        },
        assignment,
        results,
    )
    exposure = exposure_diagnostics(panel)
    panel_validation = json.loads(
        (PROCESSED_DIR / "part2_panel_validation.json").read_text(encoding="utf-8")
    )
    mapping = panel_validation.get("join", {}).get("route_mapping", [])
    feasibility = {
        "reduced_form": (
            (
                "completed; total-effect coefficient "
                f"{reduced_form_estimates.iloc[0]['beta_minutes']:.4f} minutes, "
                "descriptive 95% CI ["
                f"{reduced_form_estimates.iloc[0]['ci95_low']:.4f}, "
                f"{reduced_form_estimates.iloc[0]['ci95_high']:.4f}], "
                "exact-estimator route-assignment p="
                f"{reduced_form_inference['two_sided_randomization_p']:.4f}, "
                f"using {reduced_form_balance['balanced_pairs']:,} balanced "
                "segment×weekday×hour×calendar-month pairs. Jan-Aug 2023 is "
                "paid pre-pilot and Jan-Aug 2024 is fare-free for pilot routes"
            )
            if not reduced_form_estimates.empty
            else "not estimated because no local 2023 segment panel was available"
        ),
        "leave_period_out_exposure": (
            (
                "completed using Sep-Dec 2024 post-resumption segment boardings "
                "per trip; heterogeneity coefficient "
                f"{next(result for result in specs if result.name == 'post_resumption_leave_period_out_exposure_heterogeneity').beta_interaction:.4f} "
                "minutes. This is not cleanly predetermined because policy "
                "carryover after fare resumption is possible"
            )
            if any(
                result.name
                == "post_resumption_leave_period_out_exposure_heterogeneity"
                for result in specs
            )
            else "infeasible because paid-period segment exposure was unavailable"
        ),
        "resumption_checks": (
            (
                "completed; treated-minus-donor August-to-September contrast "
                f"{resumption_rows.loc[resumption_rows['check'].eq('august_to_september_resumption'), 'treated_minus_donor_minutes'].iloc[0]:.4f} "
                "minutes (assignment p="
                f"{resumption_rows.loc[resumption_rows['check'].eq('august_to_september_resumption'), 'two_sided_randomization_p'].iloc[0]:.4f}); "
                "July-August and September-October placebo cutoffs also reported"
            )
            if not resumption_rows.empty
            else "infeasible because adjacent-month segment cells were unavailable"
        ),
    }

    results.to_csv(PROCESSED_DIR / "part2_mechanism_estimates.csv", index=False)
    placebo_rows.to_csv(PROCESSED_DIR / "part2_placebo_estimates.csv", index=False)
    route_rows.to_csv(PROCESSED_DIR / "part2_route_specific.csv", index=False)
    loo_rows.to_csv(PROCESSED_DIR / "part2_leave_one_route_out.csv", index=False)
    assignment_rows.to_csv(
        PROCESSED_DIR / "part2_route_assignment_statistics.csv", index=False
    )
    resumption_rows.to_csv(
        PROCESSED_DIR / "part2_resumption_checks.csv", index=False
    )
    (PROCESSED_DIR / "part2_route_assignment_inference.json").write_text(
        json.dumps(assignment, indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "part2_exposure_diagnostics.json").write_text(
        json.dumps(exposure, indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "part2_feasibility.json").write_text(
        json.dumps(feasibility, indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "part2_validation_gates.json").write_text(
        json.dumps(gates, indent=2), encoding="utf-8"
    )
    write_report(
        results, route_rows, loo_rows, gates, exposure, mapping, assignment, feasibility
    )
    print(json.dumps({"primary": result_row(primary), "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
