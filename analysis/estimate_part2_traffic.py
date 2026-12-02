"""Re-estimate Part 2 effects after removing donor-route traffic noise.

The control is a predicted running time: segment distance multiplied by the
leave-one-route-out minutes per mile of paid donor routes in the same borough,
month, weekday, and hour. Pilot routes are excluded from the traffic index.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from analysis.config import PROCESSED_DIR, ensure_directories
from analysis.estimate_part2_intensity import (
    FEFit,
    _estimate_row,
    assign_intensity_bins,
    attach_intensity,
    compute_fixed_intensity,
    fit_fe_model,
    prepare_panel,
)

MIN_TRAFFIC_TRIPS = 30


def borough_of(route: str) -> str:
    """Infer the borough from an MTA route identifier."""
    route = str(route).upper()
    for prefix in ("BX", "B", "M", "Q", "S"):
        if route.startswith(prefix):
            return prefix
    return "OTHER"


def _traffic_indexes(
    donors: pd.DataFrame, keys: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-route and pooled minutes-per-mile so donors can leave themselves out."""
    route = donors.groupby(["route_unit", *keys], as_index=False).agg(
        weight=("mpm_weight", "sum"), trips=("bus_trip_count", "sum")
    )
    total = route.groupby(keys, as_index=False).agg(
        total_weight=("weight", "sum"), total_trips=("trips", "sum")
    )
    route = route.merge(total, on=keys, how="left")
    route["loo_trips"] = route["total_trips"] - route["trips"]
    route["loo_mpm"] = np.where(
        route["loo_trips"].gt(0),
        (route["total_weight"] - route["weight"]) / route["loo_trips"],
        np.nan,
    )
    total = total.copy()
    total["donor_mpm"] = np.where(
        total["total_trips"].gt(0),
        total["total_weight"] / total["total_trips"],
        np.nan,
    )
    return route, total


def add_donor_predicted_time(
    panel: pd.DataFrame, *, minimum_trips: int = MIN_TRAFFIC_TRIPS
) -> pd.DataFrame:
    """Attach donor-route predicted running time to every panel row."""
    out = panel.copy()
    out["borough"] = out["route_unit"].map(borough_of)
    distance = pd.to_numeric(out["road_distance"], errors="coerce")
    observed = pd.to_numeric(out.get("minutes_per_mile"), errors="coerce")
    computed = np.where(distance.gt(0), out["average_travel_time"] / distance, np.nan)
    out["traffic_minutes_per_mile"] = observed.where(observed.gt(0), computed)
    out["mpm_weight"] = out["traffic_minutes_per_mile"] * out["bus_trip_count"]
    donors = out.loc[
        ~out["treated_route"]
        & out["traffic_minutes_per_mile"].gt(0)
        & out["bus_trip_count"].gt(0)
        & distance.gt(0)
    ].copy()

    levels = {
        "borough_month_weekday_hour": ["borough", "month", "weekday", "hour"],
        "borough_month_hour": ["borough", "month", "hour"],
        "borough_month": ["borough", "month"],
    }
    for level, keys in levels.items():
        route, total = _traffic_indexes(donors, keys)
        out = out.merge(
            route[["route_unit", *keys, "loo_mpm", "loo_trips"]].rename(
                columns={
                    "loo_mpm": f"{level}_loo_mpm",
                    "loo_trips": f"{level}_loo_trips",
                }
            ),
            on=["route_unit", *keys],
            how="left",
        )
        out = out.merge(
            total[[*keys, "donor_mpm", "total_trips"]].rename(
                columns={
                    "donor_mpm": f"{level}_donor_mpm",
                    "total_trips": f"{level}_donor_trips",
                }
            ),
            on=keys,
            how="left",
        )

    # Coarsest → finest fallback: treated use pooled donor mpm; donors use LOO.
    treated = out["treated_route"].to_numpy(dtype=bool)
    mpm = np.full(len(out), np.nan)
    trips = np.full(len(out), np.nan)
    source = np.array([""] * len(out), dtype=object)
    for level in levels:
        candidate_mpm = np.where(
            treated, out[f"{level}_donor_mpm"], out[f"{level}_loo_mpm"]
        ).astype(float)
        candidate_trips = np.where(
            treated, out[f"{level}_donor_trips"], out[f"{level}_loo_trips"]
        ).astype(float)
        use = ~np.isfinite(mpm) & np.isfinite(candidate_mpm) & (
            candidate_trips >= minimum_trips
        )
        mpm[use] = candidate_mpm[use]
        trips[use] = candidate_trips[use]
        source[use] = level

    out["donor_minutes_per_mile"] = mpm
    out["donor_traffic_trips"] = trips
    out["traffic_index_level"] = source
    # predicted_running_time ≈ traffic noise; residual is closer to stop delay.
    out["predicted_running_time"] = out["donor_minutes_per_mile"] * distance
    out["traffic_adjusted_time"] = (
        out["average_travel_time"] - out["predicted_running_time"]
    )
    out["borough_month"] = (
        out["borough"].astype(str) + "|" + out["month"].dt.strftime("%Y-%m")
    )
    out["weight_ones"] = 1.0
    return out


def _comparison_row(
    fit: FEFit,
    *,
    specification: str,
    estimand: str,
    contrast: dict[str, float],
    units: str,
) -> dict[str, Any]:
    """Format one baseline-vs-traffic-controlled estimand row."""
    row = _estimate_row(
        fit,
        specification=specification,
        model="traffic_controlled",
        estimand=estimand,
        contrast=pd.Series(contrast),
        units=units,
    )
    row["ci_width"] = row["ci95_high"] - row["ci95_low"]
    control = "predicted_running_time"
    if control in fit.beta.index:
        row["predicted_time_coefficient"] = float(fit.beta[control])
    return row


def _fit_comparison(
    data: pd.DataFrame,
    regressors: list[str],
    *,
    specification: str,
    estimand: str,
    contrast: dict[str, float],
    units: str,
    groups: list[str],
    weight_col: str,
    outcome: str = "average_travel_time",
) -> dict[str, Any]:
    """Fit one FE spec and return its comparison-row payload."""
    fit = fit_fe_model(
        data,
        regressors,
        outcome=outcome,
        groups=groups,
        weight_col=weight_col,
    )
    return _comparison_row(
        fit,
        specification=specification,
        estimand=estimand,
        contrast=contrast,
        units=units,
    )


def run_traffic_comparison(panel: pd.DataFrame) -> pd.DataFrame:
    """Re-estimate mechanism / intensity specs with predicted_running_time control."""
    panel = add_donor_predicted_time(prepare_panel(panel))
    intensity = compute_fixed_intensity(panel)
    intensity, _ = assign_intensity_bins(intensity)
    panel = attach_intensity(panel, intensity)
    # Common sample so baseline vs traffic-controlled rows are comparable.
    available = (
        panel["primary_sample"]
        & panel["denominator_compatible"]
        & panel["predicted_running_time"].notna()
    )
    mechanism = available
    intensity_sample = available & panel["adequate_paid_coverage"].fillna(False)
    panel["free_num"] = panel["free_fare"].astype(float)
    panel["free_x_boardings_per_trip"] = panel["free_num"] * panel["boardings_per_trip"]
    panel["free_x_intensity"] = panel["free_num"] * panel["fixed_intensity_per10"]
    for quartile in range(1, 5):
        panel[f"free_q{quartile}"] = (
            panel["free_num"] * panel["pooled_quartile"].eq(quartile).astype(float)
        )

    rows: list[dict[str, Any]] = []
    mechanism_groups = ["segment_id", "month", "weekday", "hour"]
    mechanism_borough_groups = ["segment_id", "borough_month", "weekday", "hour"]
    mechanism_regressors = [
        "boardings_per_trip",
        "free_num",
        "free_x_boardings_per_trip",
    ]
    mechanism_data = panel.loc[
        mechanism,
        [
            "average_travel_time",
            "traffic_adjusted_time",
            "predicted_running_time",
            "route_unit",
            "segment_id",
            "month",
            "weekday",
            "hour",
            "borough_month",
            "weight_ones",
            *mechanism_regressors,
        ],
    ].dropna(subset=["average_travel_time", *mechanism_regressors])
    for specification, regressors, groups, outcome in (
        (
            "mechanism_baseline",
            mechanism_regressors,
            mechanism_groups,
            "average_travel_time",
        ),
        (
            "mechanism_plus_predicted_running_time",
            [*mechanism_regressors, "predicted_running_time"],
            mechanism_groups,
            "average_travel_time",
        ),
        (
            "mechanism_borough_month_fe",
            mechanism_regressors,
            mechanism_borough_groups,
            "average_travel_time",
        ),
        (
            "mechanism_predicted_time_and_borough_month_fe",
            [*mechanism_regressors, "predicted_running_time"],
            mechanism_borough_groups,
            "average_travel_time",
        ),
        (
            "mechanism_outcome_minus_predicted_time",
            mechanism_regressors,
            mechanism_groups,
            "traffic_adjusted_time",
        ),
    ):
        rows.append(
            _fit_comparison(
                mechanism_data.dropna(subset=[outcome, *regressors, *groups]),
                regressors,
                specification=specification,
                estimand="free_x_boardings_per_trip",
                contrast={"free_x_boardings_per_trip": 1.0},
                units="minutes per boarding",
                groups=groups,
                weight_col="weight_ones",
                outcome=outcome,
            )
        )

    intensity_groups = ["cell_fe", "month"]
    intensity_borough_groups = ["cell_fe", "borough_month"]
    quartile_regressors = [f"free_q{quartile}" for quartile in range(1, 5)]
    intensity_columns = [
        "average_travel_time",
        "traffic_adjusted_time",
        "predicted_running_time",
        "bus_trip_count",
        "route_unit",
        "cell_fe",
        "month",
        "borough_month",
        "free_num",
        "free_x_intensity",
        *quartile_regressors,
    ]
    intensity_data = panel.loc[intensity_sample, intensity_columns].dropna(
        subset=["average_travel_time", "free_x_intensity", "cell_fe", "month"]
    )
    intensity_specs = (
        (
            "intensity_continuous_baseline",
            ["free_num", "free_x_intensity"],
            intensity_groups,
            "average_travel_time",
        ),
        (
            "intensity_continuous_plus_predicted_running_time",
            ["free_num", "free_x_intensity", "predicted_running_time"],
            intensity_groups,
            "average_travel_time",
        ),
        (
            "intensity_continuous_borough_month_fe",
            ["free_num", "free_x_intensity"],
            intensity_borough_groups,
            "average_travel_time",
        ),
        (
            "intensity_continuous_both_controls",
            ["free_num", "free_x_intensity", "predicted_running_time"],
            intensity_borough_groups,
            "average_travel_time",
        ),
    )
    for specification, regressors, groups, outcome in intensity_specs:
        rows.append(
            _fit_comparison(
                intensity_data.dropna(subset=[outcome, *regressors, *groups]),
                regressors,
                specification=specification,
                estimand="free_x_intensity",
                contrast={"free_x_intensity": 1.0},
                units="minutes per 10 boardings/trip",
                groups=groups,
                weight_col="bus_trip_count",
                outcome=outcome,
            )
        )
    quartile_specs = (
        (
            "intensity_q4_minus_q1_baseline",
            quartile_regressors,
            intensity_groups,
            "average_travel_time",
        ),
        (
            "intensity_q4_minus_q1_plus_predicted_running_time",
            [*quartile_regressors, "predicted_running_time"],
            intensity_groups,
            "average_travel_time",
        ),
        (
            "intensity_q4_minus_q1_borough_month_fe",
            quartile_regressors,
            intensity_borough_groups,
            "average_travel_time",
        ),
        (
            "intensity_q4_minus_q1_both_controls",
            [*quartile_regressors, "predicted_running_time"],
            intensity_borough_groups,
            "average_travel_time",
        ),
    )
    for specification, regressors, groups, outcome in quartile_specs:
        rows.append(
            _fit_comparison(
                intensity_data.dropna(subset=[outcome, *regressors, *groups]),
                regressors,
                specification=specification,
                estimand="q4_minus_q1",
                contrast={"free_q4": 1.0, "free_q1": -1.0},
                units="minutes",
                groups=groups,
                weight_col="bus_trip_count",
                outcome=outcome,
            )
        )

    result = pd.DataFrame(rows)
    result["sample_rows_with_traffic_prediction"] = int(available.sum())
    result["traffic_prediction_share"] = float(available.mean())
    return result


def main() -> None:
    # Writes part2_traffic_controlled_estimates.csv comparing baseline vs mpm control.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", default=str(PROCESSED_DIR / "part2_segment_boarding_panel.csv")
    )
    args = parser.parse_args()
    ensure_directories()
    panel = pd.read_csv(args.panel, parse_dates=["month"])
    for column in ("treated_route", "primary_sample", "weekday_peak"):
        if panel[column].dtype == object:
            panel[column] = panel[column].astype(str).str.lower().eq("true")
    result = run_traffic_comparison(panel)
    destination = PROCESSED_DIR / "part2_traffic_control_comparison.csv"
    result.to_csv(destination, index=False)
    (PROCESSED_DIR / "part2_traffic_control_comparison.json").write_text(
        result.to_json(orient="records", indent=2), encoding="utf-8"
    )
    print(
        result[
            [
                "specification",
                "estimate",
                "se_route_clustered_descriptive",
                "ci_width",
                "n",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
