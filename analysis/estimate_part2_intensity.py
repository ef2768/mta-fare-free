"""Exploratory Part 2 heterogeneity by fixed segment boarding intensity.

This extension is intentionally separate from the confirmatory Part 2 analysis.
The exposure is a Sep-Dec 2024 post-resumption proxy and may retain pilot
carryover; it is not a clean pre-treatment characteristic.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analysis.config import PROCESSED_DIR, TREATED_UNITS, ensure_directories
from analysis.estimate_part2 import absorb_fixed_effects

PAID_START = pd.Timestamp("2024-09-01")
PAID_END = pd.Timestamp("2024-12-01")
MIN_PAID_MONTHS = 3
MIN_PAID_CELLS = 30
RANDOM_SEED = 20261123


@dataclass
class FEFit:
    """Coefficients and clustered covariance after FE absorption."""
    beta: pd.Series
    covariance: pd.DataFrame
    n: int
    clusters: int
    absorption: dict[str, Any]


def prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Normalize fields and define the denominator-compatible peak sample.

    free_fare here is Jan–Aug 2024 on treated routes (APC window only).
    cell_fe = segment × weekday × hour for within-cell FE absorption.
    """
    out = panel.copy()
    out["month"] = pd.to_datetime(out["month"]).dt.to_period("M").dt.to_timestamp()
    for column in ("treated_route", "primary_sample", "weekday_peak"):
        if column in out:
            if out[column].dtype == object:
                out[column] = out[column].astype(str).str.lower().eq("true")
            else:
                out[column] = out[column].astype(bool)
    out["denominator_compatible"] = (
        pd.to_numeric(out["bus_trip_count"], errors="coerce").ge(5)
        & pd.to_numeric(out["boardings_per_trip"], errors="coerce").le(100)
        & pd.to_numeric(out["boardings_per_trip"], errors="coerce").ge(0)
    )
    out["free_fare"] = (
        out["route_unit"].isin(TREATED_UNITS)
        & out["month"].between("2024-01-01", "2024-08-01")
    )
    out["cell_fe"] = (
        out["segment_id"].astype(str)
        + "|"
        + out["weekday"].astype(str)
        + "|"
        + out["hour"].astype(str)
    )
    return out


def compute_fixed_intensity(
    panel: pd.DataFrame,
    *,
    min_paid_months: int = MIN_PAID_MONTHS,
    min_paid_cells: int = MIN_PAID_CELLS,
) -> pd.DataFrame:
    """Calculate paid-period segment intensity as a ratio of sums.

    Only Sep-Dec cells with at least five trips and no more than 100 mapped
    boardings per trip enter either side of the ratio.
    """
    paid = panel.loc[
        panel["month"].between(PAID_START, PAID_END)
        & panel["denominator_compatible"]
        & panel["primary_sample"]
    ].copy()
    grouped = (
        paid.groupby(["route_unit", "segment_id"], as_index=False)
        .agg(
            paid_segment_boardings=("segment_boardings", "sum"),
            paid_bus_trips=("bus_trip_count", "sum"),
            paid_compatible_cells=("segment_id", "size"),
            paid_months=("month", "nunique"),
        )
    )
    grouped["fixed_intensity_bpt"] = (
        grouped["paid_segment_boardings"] / grouped["paid_bus_trips"]
    )
    grouped["adequate_paid_coverage"] = (
        grouped["paid_months"].ge(min_paid_months)
        & grouped["paid_compatible_cells"].ge(min_paid_cells)
        & grouped["paid_bus_trips"].gt(0)
        & np.isfinite(grouped["fixed_intensity_bpt"])
    )
    return grouped


def _quartile_codes(values: pd.Series) -> tuple[pd.Series, list[float]]:
    """Return four non-overlapping value quartiles and their observed cutoffs."""
    clean = pd.to_numeric(values, errors="coerce")
    _, edges = pd.qcut(clean, 4, retbins=True, duplicates="raise")
    codes = pd.cut(
        clean,
        bins=edges,
        labels=[1, 2, 3, 4],
        include_lowest=True,
        duplicates="raise",
    ).astype("Int64")
    return codes, [float(value) for value in edges]


def assign_intensity_bins(
    intensity: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign pooled absolute quartiles and within-route quartiles.

    Q4−Q1 contrasts use these fixed bins; intensity itself is not re-estimated
    inside the free-fare months.
    """
    out = intensity.copy()
    out["pooled_quartile"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["within_route_quartile"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    summaries: list[dict[str, Any]] = []
    eligible = out["adequate_paid_coverage"]
    pooled_codes, pooled_edges = _quartile_codes(out.loc[eligible, "fixed_intensity_bpt"])
    out.loc[eligible, "pooled_quartile"] = pooled_codes
    for quartile in range(1, 5):
        values = out.loc[eligible & out["pooled_quartile"].eq(quartile), "fixed_intensity_bpt"]
        summaries.append(
            {
                "binning": "pooled_absolute",
                "route_unit": "ALL",
                "quartile": quartile,
                "lower_cutoff_bpt": pooled_edges[quartile - 1],
                "upper_cutoff_bpt": pooled_edges[quartile],
                "segments": int(len(values)),
                "minimum_observed_bpt": float(values.min()),
                "maximum_observed_bpt": float(values.max()),
            }
        )
    for route, indexes in out.loc[eligible].groupby("route_unit").groups.items():
        codes, edges = _quartile_codes(out.loc[indexes, "fixed_intensity_bpt"])
        out.loc[indexes, "within_route_quartile"] = codes
        for quartile in range(1, 5):
            mask = codes.eq(quartile)
            values = out.loc[indexes, "fixed_intensity_bpt"].loc[mask]
            summaries.append(
                {
                    "binning": "within_route",
                    "route_unit": str(route),
                    "quartile": quartile,
                    "lower_cutoff_bpt": edges[quartile - 1],
                    "upper_cutoff_bpt": edges[quartile],
                    "segments": int(len(values)),
                    "minimum_observed_bpt": float(values.min()),
                    "maximum_observed_bpt": float(values.max()),
                }
            )
    return out, pd.DataFrame(summaries)


def attach_intensity(panel: pd.DataFrame, intensity: pd.DataFrame) -> pd.DataFrame:
    """Merge fixed paid-period intensity bins onto the mechanism panel."""
    columns = [
        "segment_id",
        "fixed_intensity_bpt",
        "adequate_paid_coverage",
        "pooled_quartile",
        "within_route_quartile",
    ]
    out = panel.merge(intensity[columns], on="segment_id", how="left", validate="many_to_one")
    out["fixed_intensity_per10"] = out["fixed_intensity_bpt"] / 10.0
    out["log1p_fixed_intensity"] = np.log1p(out["fixed_intensity_bpt"])
    return out


def construct_model_frame(
    panel: pd.DataFrame,
    regressors: Iterable[str],
    *,
    mask: pd.Series,
) -> pd.DataFrame:
    """Construct the weighted FE model frame used by every pooled estimate."""
    columns = [
        "average_travel_time",
        "bus_trip_count",
        "route_unit",
        "cell_fe",
        "month",
        *regressors,
    ]
    data = panel.loc[mask, columns].dropna().copy()
    data = data.loc[data["bus_trip_count"].gt(0)]
    if data.empty:
        raise ValueError("No observations remain in the requested model")
    return data


def fit_fe_model(
    data: pd.DataFrame,
    regressors: list[str],
    *,
    outcome: str = "average_travel_time",
    groups: list[str] | None = None,
    weight_col: str = "bus_trip_count",
) -> FEFit:
    """Fit trip-weighted WLS after absorbing cell_fe and month (by default)."""
    group_columns = groups or ["cell_fe", "month"]
    columns = [outcome, *regressors]
    residual, absorption = absorb_fixed_effects(
        data,
        columns,
        group_columns,
        weights=data[weight_col],
    )
    weights = data[weight_col].to_numpy(dtype=float)
    sqrt_w = np.sqrt(weights)
    y = residual[outcome].to_numpy(dtype=float) * sqrt_w
    x = residual[regressors].to_numpy(dtype=float) * sqrt_w[:, None]
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    errors = y - x @ beta
    meat = np.zeros((len(regressors), len(regressors)))
    clusters = data["route_unit"].astype(str).to_numpy()
    unique_clusters = pd.unique(clusters)
    for cluster in unique_clusters:
        score = x[clusters == cluster].T @ errors[clusters == cluster, None]
        meat += score @ score.T
    n, k = x.shape
    scale = (
        (len(unique_clusters) / (len(unique_clusters) - 1)) * ((n - 1) / (n - k))
        if len(unique_clusters) > 1 and n > k
        else 1.0
    )
    covariance = scale * xtx_inv @ meat @ xtx_inv
    return FEFit(
        beta=pd.Series(beta, index=regressors),
        covariance=pd.DataFrame(covariance, index=regressors, columns=regressors),
        n=int(n),
        clusters=int(len(unique_clusters)),
        absorption=absorption,
    )


def _estimate_row(
    fit: FEFit,
    *,
    specification: str,
    model: str,
    estimand: str,
    contrast: pd.Series,
    units: str,
) -> dict[str, Any]:
    """Package a linear contrast of FE coefficients with descriptive SEs."""
    contrast = contrast.reindex(fit.beta.index, fill_value=0.0)
    estimate = float(contrast @ fit.beta)
    variance = float(contrast @ fit.covariance @ contrast)
    se = float(np.sqrt(max(variance, 0.0)))
    return {
        "specification": specification,
        "model": model,
        "estimand": estimand,
        "estimate": estimate,
        "se_route_clustered_descriptive": se,
        "ci95_low": estimate - 1.96 * se,
        "ci95_high": estimate + 1.96 * se,
        "units": units,
        "expected_sign": "negative",
        "sign_matches_expected": bool(estimate < 0),
        "n": fit.n,
        "route_clusters": fit.clusters,
        "fe_iterations": int(fit.absorption["iterations"]),
        "max_abs_fe_mean": float(fit.absorption["max_abs_group_mean"]),
    }


def fit_continuous(
    panel: pd.DataFrame, *, specification: str, mask: pd.Series, log_model: bool = False
) -> list[dict[str, Any]]:
    """Free × continuous fixed-intensity interaction (levels or log1p)."""
    exposure = "log1p_fixed_intensity" if log_model else "fixed_intensity_per10"
    interaction = f"free_x_{exposure}"
    panel[interaction] = panel["free_fare"].astype(float) * panel[exposure]
    regressors = ["free_fare_num", interaction]
    panel["free_fare_num"] = panel["free_fare"].astype(float)
    data = construct_model_frame(panel, regressors, mask=mask)
    fit = fit_fe_model(data, regressors)
    units = (
        "minutes per one-unit increase in log1p(boardings/trip)"
        if log_model
        else "minutes per 10 boardings/trip"
    )
    rows = [
        _estimate_row(
            fit,
            specification=specification,
            model="log1p_continuous" if log_model else "continuous",
            estimand="free_x_intensity",
            contrast=pd.Series({interaction: 1.0}),
            units=units,
        )
    ]
    rows.append(
        _estimate_row(
            fit,
            specification=specification,
            model="log1p_continuous" if log_model else "continuous",
            estimand="free_main_at_zero_intensity",
            contrast=pd.Series({"free_fare_num": 1.0}),
            units="minutes",
        )
    )
    return rows


def fit_quartiles(
    panel: pd.DataFrame,
    *,
    specification: str,
    mask: pd.Series,
    bin_column: str,
) -> list[dict[str, Any]]:
    """Free × quartile indicators for Q4−Q1 intensity contrasts."""
    regressors = []
    for quartile in range(1, 5):
        column = f"free_q{quartile}"
        panel[column] = (
            panel["free_fare"].astype(float) * panel[bin_column].eq(quartile).astype(float)
        )
        regressors.append(column)
    data = construct_model_frame(panel, regressors, mask=mask & panel[bin_column].notna())
    fit = fit_fe_model(data, regressors)
    rows = []
    for quartile, column in enumerate(regressors, start=1):
        rows.append(
            _estimate_row(
                fit,
                specification=specification,
                model=f"quartiles_{bin_column}",
                estimand=f"free_effect_q{quartile}",
                contrast=pd.Series({column: 1.0}),
                units="minutes",
            )
        )
    rows.append(
        _estimate_row(
            fit,
            specification=specification,
            model=f"quartiles_{bin_column}",
            estimand="q4_minus_q1",
            contrast=pd.Series({"free_q4": 1.0, "free_q1": -1.0}),
            units="minutes",
        )
    )
    return rows


def calculate_contrast(
    estimates: pd.Series, covariance: pd.DataFrame, contrast: pd.Series
) -> tuple[float, float]:
    """Calculate a linear contrast and standard error (public for unit tests)."""
    vector = contrast.reindex(estimates.index, fill_value=0.0)
    return float(vector @ estimates), float(np.sqrt(max(vector @ covariance @ vector, 0.0)))


def route_high_low_statistics(panel: pd.DataFrame) -> pd.DataFrame:
    """Equal-route high-minus-low Jan-Aug versus Sep-Dec diagnostic."""
    work = panel.loc[
        panel["primary_sample"]
        & panel["denominator_compatible"]
        & panel["adequate_paid_coverage"].fillna(False)
        & panel["within_route_quartile"].isin([1, 4])
    ].copy()
    work["period"] = np.where(work["month"].le("2024-08-01"), "jan_aug", "sep_dec")
    work["bin"] = np.where(work["within_route_quartile"].eq(4), "high_q4", "low_q1")
    work["weighted_time"] = work["average_travel_time"] * work["bus_trip_count"]
    collapsed = (
        work.groupby(["route_unit", "period", "bin"], as_index=False)
        .agg(weighted_time=("weighted_time", "sum"), bus_trips=("bus_trip_count", "sum"))
    )
    collapsed["mean_minutes"] = collapsed["weighted_time"] / collapsed["bus_trips"]
    means = collapsed.pivot(index="route_unit", columns=["period", "bin"], values="mean_minutes")
    trips = collapsed.pivot(index="route_unit", columns=["period", "bin"], values="bus_trips")
    required = [
        ("jan_aug", "high_q4"),
        ("sep_dec", "high_q4"),
        ("jan_aug", "low_q1"),
        ("sep_dec", "low_q1"),
    ]
    complete = means.dropna(subset=required)
    rows = []
    for route in complete.index:
        high_change = means.loc[route, ("jan_aug", "high_q4")] - means.loc[route, ("sep_dec", "high_q4")]
        low_change = means.loc[route, ("jan_aug", "low_q1")] - means.loc[route, ("sep_dec", "low_q1")]
        rows.append(
            {
                "route_unit": str(route),
                "is_treated": str(route) in TREATED_UNITS,
                "high_jan_aug_minus_sep_dec_minutes": float(high_change),
                "low_jan_aug_minus_sep_dec_minutes": float(low_change),
                "high_minus_low_change_minutes": float(high_change - low_change),
                "high_jan_aug_trips": float(trips.loc[route, ("jan_aug", "high_q4")]),
                "high_sep_dec_trips": float(trips.loc[route, ("sep_dec", "high_q4")]),
                "low_jan_aug_trips": float(trips.loc[route, ("jan_aug", "low_q1")]),
                "low_sep_dec_trips": float(trips.loc[route, ("sep_dec", "low_q1")]),
            }
        )
    return pd.DataFrame(rows)


def placebo_inference(
    route_statistics: pd.DataFrame,
    donor_pool: pd.DataFrame,
    *,
    draws: int = 10_000,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare treated equal-route statistic with matched-donor assignments."""
    statistics = route_statistics.set_index("route_unit")["high_minus_low_change_minutes"]
    selected = donor_pool.loc[donor_pool["selected_final"].astype(bool)]
    eligible = {
        treated: sorted(
            set(
                selected.loc[
                    selected["treated_route"].eq(treated), "donor_route"
                ].astype(str)
            )
            & set(statistics.index)
        )
        for treated in sorted(TREATED_UNITS)
    }
    missing = [treated for treated, donors in eligible.items() if not donors]
    if missing:
        raise ValueError(f"No eligible route statistic for donor sets: {missing}")
    treated_values = statistics.reindex(sorted(TREATED_UNITS)).dropna()
    if len(treated_values) != len(TREATED_UNITS):
        raise ValueError("Not all treated routes have a route diagnostic")
    actual = float(treated_values.mean())
    rng = np.random.default_rng(seed)
    placebo = np.empty(draws)
    for draw in range(draws):
        placebo[draw] = np.mean(
            [
                statistics.loc[str(rng.choice(eligible[treated]))]
                for treated in sorted(TREATED_UNITS)
            ]
        )
    center = float(np.mean(placebo))
    p_left = float((1 + np.sum(placebo <= actual)) / (draws + 1))
    p_two = float(
        (1 + np.sum(np.abs(placebo - center) >= abs(actual - center))) / (draws + 1)
    )
    result = {
        "statistic": (
            "equal-route mean of (Q4 Jan-Aug minus Sep-Dec travel time) minus "
            "(Q1 Jan-Aug minus Sep-Dec travel time), with route-period-bin means "
            "weighted by bus trips"
        ),
        "expected_sign": "negative",
        "is_pooled_fe_coefficient": False,
        "actual_treated_equal_route_mean_minutes": actual,
        "placebo_mean_minutes": center,
        "placebo_q025_minutes": float(np.quantile(placebo, 0.025)),
        "placebo_q975_minutes": float(np.quantile(placebo, 0.975)),
        "one_sided_negative_p": p_left,
        "two_sided_p": p_two,
        "draws": draws,
        "seed": seed,
        "treated_routes": sorted(TREATED_UNITS),
        "eligible_donors_by_treated_route": eligible,
    }
    draws_frame = pd.DataFrame(
        {"draw": np.arange(1, draws + 1), "placebo_statistic_minutes": placebo}
    )
    return result, draws_frame


def run_analysis(
    panel: pd.DataFrame, donor_pool: pd.DataFrame, *, draws: int = 10_000
) -> dict[str, Any]:
    """Run the intensity heterogeneity suite and write diagnostic tables."""
    panel = prepare_panel(panel)
    intensity = compute_fixed_intensity(panel)
    intensity, bin_summary = assign_intensity_bins(intensity)
    panel = attach_intensity(panel, intensity)
    base = (
        panel["primary_sample"]
        & panel["denominator_compatible"]
        & panel["adequate_paid_coverage"].fillna(False)
    )
    trim_low, trim_high = intensity.loc[
        intensity["adequate_paid_coverage"], "fixed_intensity_bpt"
    ].quantile([0.01, 0.99])
    specifications = {
        "primary": base,
        "exclude_BX18AB": base & ~panel["route_unit"].eq("BX18AB"),
        "am_peak": base & panel["hour"].isin([7, 8, 9]),
        "pm_peak": base & panel["hour"].isin([16, 17, 18]),
        "min_10_trips": base & panel["bus_trip_count"].ge(10),
        "trim_intensity_1_99": (
            base & panel["fixed_intensity_bpt"].between(trim_low, trim_high)
        ),
    }
    rows: list[dict[str, Any]] = []
    for name, mask in specifications.items():
        rows.extend(fit_continuous(panel, specification=name, mask=mask))
        rows.extend(
            fit_quartiles(
                panel,
                specification=name,
                mask=mask,
                bin_column="pooled_quartile",
            )
        )
    rows.extend(
        fit_continuous(panel, specification="primary_log1p", mask=base, log_model=True)
    )
    rows.extend(
        fit_quartiles(
            panel,
            specification="primary_within_route_bins",
            mask=base,
            bin_column="within_route_quartile",
        )
    )
    estimates = pd.DataFrame(rows)
    route_statistics = route_high_low_statistics(panel)
    inference, placebo_draws = placebo_inference(
        route_statistics, donor_pool, draws=draws
    )
    assumptions = {
        "analysis_status": "separate exploratory Part 2 extension",
        "does_not_change_existing_part2_decision": True,
        "exposure": (
            "Fixed segment normal boarding intensity is total mapped segment "
            "boardings divided by total segment bus trips in Sep-Dec 2024."
        ),
        "exposure_period": "paid post-resumption Sep-Dec 2024",
        "exposure_is_clean_pretreatment": False,
        "carryover_warning": (
            "The proxy is post-resumption and leave-period-out, but pilot effects "
            "may carry into Sep-Dec; it is not a clean pre-treatment exposure."
        ),
        "denominator_compatible_cells": (
            "weekday-peak cells with at least 5 bus trips, nonnegative intensity, "
            "and no more than 100 mapped boardings per trip"
        ),
        "adequate_paid_coverage": {
            "minimum_distinct_paid_months": MIN_PAID_MONTHS,
            "minimum_denominator_compatible_paid_cells": MIN_PAID_CELLS,
        },
        "primary_model": (
            "Trip-weighted travel-time WLS with segment×weekday×hour and calendar "
            "month fixed effects; descriptive route-clustered covariance."
        ),
        "continuous_scale": "interaction coefficient is minutes per 10 boardings/trip",
        "segmented_primary": "pooled absolute segment-intensity quartiles",
        "segmented_robustness": "within-route segment-intensity quartiles",
        "expected_sign": "negative for continuous interaction and Q4-Q1",
        "trim_cutoffs_bpt": [float(trim_low), float(trim_high)],
        "eligible_segments": int(intensity["adequate_paid_coverage"].sum()),
        "total_segments_observed_paid_period": int(len(intensity)),
        "eligible_routes": int(
            intensity.loc[intensity["adequate_paid_coverage"], "route_unit"].nunique()
        ),
    }
    return {
        "intensity": intensity,
        "bin_summary": bin_summary,
        "estimates": estimates,
        "route_statistics": route_statistics,
        "inference": inference,
        "placebo_draws": placebo_draws,
        "assumptions": assumptions,
    }


def main() -> None:
    # Writes part2_intensity_estimates.csv and placebo / bin diagnostics.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", default=str(PROCESSED_DIR / "part2_segment_boarding_panel.csv")
    )
    parser.add_argument(
        "--donor-pool", default=str(PROCESSED_DIR / "final_donor_pool.csv")
    )
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    ensure_directories()
    outputs = run_analysis(
        pd.read_csv(args.panel, parse_dates=["month"]),
        pd.read_csv(args.donor_pool),
        draws=args.draws,
    )
    outputs["intensity"].to_csv(
        PROCESSED_DIR / "part2_intensity_segments.csv", index=False
    )
    outputs["bin_summary"].to_csv(
        PROCESSED_DIR / "part2_intensity_bin_summary.csv", index=False
    )
    outputs["estimates"].to_csv(
        PROCESSED_DIR / "part2_intensity_estimates.csv", index=False
    )
    outputs["route_statistics"].to_csv(
        PROCESSED_DIR / "part2_intensity_route_diagnostics.csv", index=False
    )
    outputs["placebo_draws"].to_csv(
        PROCESSED_DIR / "part2_intensity_placebo_draws.csv", index=False
    )
    (PROCESSED_DIR / "part2_intensity_placebo_inference.json").write_text(
        json.dumps(outputs["inference"], indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "part2_intensity_assumptions.json").write_text(
        json.dumps(outputs["assumptions"], indent=2), encoding="utf-8"
    )
    primary = outputs["estimates"].loc[
        outputs["estimates"]["specification"].eq("primary")
        & outputs["estimates"]["estimand"].isin(["free_x_intensity", "q4_minus_q1"])
    ]
    print(primary.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
