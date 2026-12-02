"""Part 1 classical synthetic controls for route-level weekday-peak outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analysis.build_panel import canonical_route
from analysis.config import (
    DATASETS,
    PROCESSED_DIR,
    RAW_DIR,
    REPORT_DIR,
    TREATED_UNITS,
    ensure_directories,
)
from analysis.socrata import CachedSocrataClient

# Strict SC months: Sep 2023 transition excluded from pre and pilot averages.
PRE_START = pd.Timestamp("2022-09-01")
PRE_END = pd.Timestamp("2023-08-01")
PILOT_START = pd.Timestamp("2023-10-01")
PILOT_END = pd.Timestamp("2024-08-01")
POST_START = pd.Timestamp("2024-09-01")
POST_END = pd.Timestamp("2024-12-01")
SCHEDULE_SNAPSHOT = "2023-09-06T00:00:00"
MAX_DONORS = 20

# True → index outcome to pre-period mean (=100) before fitting weights.
OUTCOMES = {
    "average_speed_mph": False,
    "actual_peak_trips": True,
    "scheduled_peak_trips": True,
    "total_operating_time": True,
}


@dataclass
class SyntheticFit:
    monthly: pd.DataFrame
    weights: pd.DataFrame
    pre_rmspe: float
    pre_rmspe_pct: float
    optimizer_success: bool


def load_primary_panel(path: Path) -> pd.DataFrame:
    panel = pd.read_csv(path, parse_dates=["month"])
    primary = panel[panel["primary_sample"].astype(bool)].copy()
    primary = primary.sort_values(["route_unit", "month"])
    if primary.duplicated(["route_unit", "month"]).any():
        raise ValueError("Primary sample has duplicate route-month observations")
    return primary


def fetch_historical_route_stops(
    client: CachedSocrataClient, *, refresh: bool
) -> list[dict[str, Any]]:
    return client.query(
        DATASETS["schedule_2023"]["id"],
        params={
            "$select": "route_id,stop_id",
            "$where": (
                f"schedule_date='{SCHEDULE_SNAPSHOT}' "
                "and revenue_stop='1'"
            ),
            "$group": "route_id,stop_id",
            "$order": "route_id,stop_id",
        },
        cache_name="schedule_2023_route_stops_snapshot",
        refresh=refresh,
    )


def build_stop_sets(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    stop_sets: dict[str, set[str]] = {}
    for row in rows:
        route = canonical_route(row["route_id"])
        stop_sets.setdefault(route, set()).add(str(row["stop_id"]))
    return stop_sets


def route_features(primary: pd.DataFrame) -> pd.DataFrame:
    """Pre-pilot speed/service features used only for donor distance ranking."""
    pre = primary[primary["month"].between(PRE_START, PRE_END)].copy()

    def summarize(group: pd.DataFrame) -> pd.Series:
        group = group.sort_values("month")
        month_number = (
            group["month"].dt.year * 12 + group["month"].dt.month
        ).to_numpy(dtype=float)
        speed = group["average_speed_mph"].to_numpy(dtype=float)
        trend = float(np.polyfit(month_number, speed, 1)[0]) if len(group) >= 2 else 0.0
        return pd.Series(
            {
                "pre_months": group["month"].nunique(),
                "mean_speed": group["average_speed_mph"].mean(),
                "speed_sd": group["average_speed_mph"].std(ddof=0),
                "speed_trend": trend,
                "mean_service_ratio": group["service_delivered_ratio"].mean(),
                "log_scheduled_trips": np.log1p(
                    group["scheduled_peak_trips"].mean()
                ),
                "log_operating_time": np.log1p(
                    group["total_operating_time"].mean()
                ),
            }
        )

    return pre.groupby("route_unit").apply(summarize, include_groups=False)


def standardized_distances(
    features: pd.DataFrame, treated: str, candidates: list[str]
) -> pd.Series:
    columns = [
        "mean_speed",
        "speed_sd",
        "speed_trend",
        "mean_service_ratio",
        "log_scheduled_trips",
        "log_operating_time",
    ]
    sample = features.loc[[treated, *candidates], columns].copy()
    scale = sample.std(ddof=0).replace(0, 1).fillna(1)
    standardized = (sample - sample.mean()) / scale
    difference = standardized.loc[candidates] - standardized.loc[treated]
    return np.sqrt((difference**2).sum(axis=1))


def freeze_donor_pool(
    primary: pd.DataFrame, stop_sets: dict[str, set[str]]
) -> pd.DataFrame:
    """Apply hard rules then keep up to MAX_DONORS nearest pre-feature matches.

    Hard rules (pre-outcome only): same borough, complete window, stop sets
    present, and exclude likely corridor spillover via historical stop overlap.
    selected_final = classical SC donor set; passes_hard_rules = ridge pool.
    """
    features = route_features(primary)
    route_borough = primary.groupby("route_unit")["borough"].agg(
        lambda values: values.mode().iloc[0]
    )
    preliminary = sorted(
        primary.loc[primary["donor_eligible"].astype(bool), "route_unit"].unique()
    )
    all_months = pd.period_range(PRE_START, POST_END, freq="M").to_timestamp()
    rows: list[dict[str, Any]] = []

    for treated in sorted(TREATED_UNITS):
        treated_borough = route_borough[treated]
        treated_stops = stop_sets.get(treated, set())
        treated_pre_months = set(
            primary.loc[
                primary["route_unit"].eq(treated)
                & primary["month"].between(PRE_START, PRE_END),
                "month",
            ]
        )
        eligible_for_distance: list[str] = []
        route_rows: list[dict[str, Any]] = []

        for donor in preliminary:
            donor_rows = primary[primary["route_unit"].eq(donor)]
            donor_months = set(donor_rows["month"])
            same_borough = route_borough.get(donor) == treated_borough
            complete_pre = treated_pre_months.issubset(donor_months)
            complete_window = set(all_months).issubset(donor_months)
            donor_stops = stop_sets.get(donor, set())
            shared_stops = len(treated_stops & donor_stops)
            smaller_route_stops = min(len(treated_stops), len(donor_stops))
            overlap_share = (
                shared_stops / smaller_route_stops if smaller_route_stops else np.nan
            )
            # Shared stops screen: drop likely corridor neighbors as donors.
            spillover = shared_stops >= 5 or (
                shared_stops >= 3 and overlap_share >= 0.20
            )
            has_stops = bool(treated_stops and donor_stops)
            eligible = (
                same_borough
                and complete_pre
                and complete_window
                and has_stops
                and not spillover
                and donor in features.index
            )
            if eligible:
                eligible_for_distance.append(donor)

            reasons = []
            if not same_borough:
                reasons.append("different_borough")
            if not complete_pre:
                reasons.append("incomplete_pre_period")
            if not complete_window:
                reasons.append("incomplete_analysis_window")
            if not has_stops:
                reasons.append("missing_historical_stop_set")
            if spillover:
                reasons.append("possible_corridor_spillover")
            route_rows.append(
                {
                    "treated_route": treated,
                    "donor_route": donor,
                    "borough": route_borough.get(donor),
                    "same_borough": same_borough,
                    "complete_pre_period": complete_pre,
                    "complete_analysis_window": complete_window,
                    "shared_stops": shared_stops,
                    "stop_overlap_share": overlap_share,
                    "spillover_excluded": spillover,
                    "passes_hard_rules": eligible,
                    "exclusion_reasons": ";".join(reasons),
                }
            )

        if len(eligible_for_distance) < 5:
            raise ValueError(
                f"Only {len(eligible_for_distance)} eligible donors for {treated}"
            )
        distances = standardized_distances(features, treated, eligible_for_distance)
        selected = set(distances.nsmallest(min(MAX_DONORS, len(distances))).index)
        for row in route_rows:
            donor = row["donor_route"]
            row["pre_distance"] = (
                float(distances[donor]) if donor in distances.index else np.nan
            )
            row["selected_final"] = donor in selected
        rows.extend(route_rows)

    result = pd.DataFrame(rows)
    selected_counts = result.groupby("treated_route")["selected_final"].sum()
    if (selected_counts < 5).any():
        raise ValueError(f"Insufficient final donors: {selected_counts.to_dict()}")
    return result


def solve_simplex(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Classical SC: nonnegative weights summing to one that match pre path y."""
    donor_count = x.shape[1]
    initial = np.repeat(1 / donor_count, donor_count)

    def objective(weights: np.ndarray) -> float:
        residual = y - x @ weights
        return float(residual @ residual + 1e-8 * (weights @ weights))

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * donor_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 2_000, "ftol": 1e-9},
    )
    if result.success:
        weights = np.clip(result.x, 0, 1)
        weights = weights / weights.sum()
        return weights, True

    # SLSQP sometimes reports a line-search failure on otherwise ordinary
    # convex fits. Projected gradient descent is a deterministic fallback for
    # the same nonnegative, sum-to-one problem.
    weights = initial.copy()
    lipschitz = 2 * np.linalg.norm(x, ord=2) ** 2 + 2e-8
    converged = False
    for _ in range(20_000):
        gradient = 2 * x.T @ (x @ weights - y) + 2e-8 * weights
        candidate = project_simplex(weights - gradient / lipschitz)
        if np.linalg.norm(candidate - weights) < 1e-10:
            converged = True
            weights = candidate
            break
        weights = candidate
    return weights, converged


def project_simplex(values: np.ndarray) -> np.ndarray:
    """Project a vector onto nonnegative weights that sum to one."""
    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered)
    valid = ordered - (cumulative - 1) / np.arange(1, len(values) + 1) > 0
    rho = np.nonzero(valid)[0][-1]
    threshold = (cumulative[rho] - 1) / (rho + 1)
    return np.maximum(values - threshold, 0)


def fit_synthetic(
    primary: pd.DataFrame,
    treated: str,
    donors: list[str],
    outcome: str,
    *,
    index_to_pre_mean: bool,
    fit_start: pd.Timestamp = PRE_START,
    fit_end: pd.Timestamp = PRE_END,
) -> SyntheticFit:
    """Fit weights on [fit_start, fit_end]; project synthetic path for all months."""
    values = primary.pivot(index="month", columns="route_unit", values=outcome)
    needed = [treated, *donors]
    values = values[needed].sort_index()
    pre_months = values.index.to_series().between(fit_start, fit_end)
    pre_months &= values[treated].notna()
    if values.loc[pre_months, donors].isna().any().any():
        raise ValueError(f"Missing pre-period donor values for {treated} {outcome}")

    transformed = values.copy()
    if index_to_pre_mean:
        means = transformed.loc[pre_months].mean()
        transformed = transformed.divide(means).multiply(100)

    y_pre = transformed.loc[pre_months, treated].to_numpy(dtype=float)
    x_pre = transformed.loc[pre_months, donors].to_numpy(dtype=float)
    weights, success = solve_simplex(y_pre, x_pre)
    # Weights are frozen from pre only; synthetic continues into pilot/post.
    synthetic = transformed[donors].to_numpy(dtype=float) @ weights
    monthly = pd.DataFrame(
        {
            "month": transformed.index,
            "treated_route": treated,
            "outcome": (
                f"{outcome}_index" if index_to_pre_mean else outcome
            ),
            "actual": transformed[treated].to_numpy(dtype=float),
            "synthetic": synthetic,
        }
    )
    monthly["gap"] = monthly["actual"] - monthly["synthetic"]
    monthly["gap_pct"] = 100 * monthly["gap"] / monthly["synthetic"]
    monthly["policy_period"] = np.select(
        [
            monthly["month"].between(PRE_START, PRE_END),
            monthly["month"].eq(pd.Timestamp("2023-09-01")),
            monthly["month"].between(PILOT_START, PILOT_END),
            monthly["month"].between(POST_START, POST_END),
        ],
        ["pre", "transition", "pilot", "post"],
        default="outside",
    )
    fit_period = monthly["month"].between(fit_start, fit_end)
    pre_gap = monthly.loc[fit_period, "gap"].dropna()
    pre_rmspe = float(np.sqrt(np.mean(pre_gap**2)))
    pre_actual_mean = float(
        monthly.loc[fit_period, "actual"].mean()
    )
    weight_frame = pd.DataFrame(
        {
            "treated_route": treated,
            "outcome": monthly["outcome"].iloc[0],
            "donor_route": donors,
            "weight": weights,
        }
    )
    return SyntheticFit(
        monthly=monthly,
        weights=weight_frame,
        pre_rmspe=pre_rmspe,
        pre_rmspe_pct=100 * pre_rmspe / pre_actual_mean,
        optimizer_success=success,
    )


def summarize_fit(fit: SyntheticFit) -> dict[str, Any]:
    monthly = fit.monthly

    def period_stats(period: str) -> tuple[float, float, float]:
        rows = monthly[monthly["policy_period"].eq(period)]
        actual = float(rows["actual"].mean())
        synthetic = float(rows["synthetic"].mean())
        effect_pct = 100 * (actual - synthetic) / synthetic
        return actual, synthetic, effect_pct

    pilot_actual, pilot_synthetic, pilot_effect = period_stats("pilot")
    post_actual, post_synthetic, post_effect = period_stats("post")
    return {
        "treated_route": monthly["treated_route"].iloc[0],
        "outcome": monthly["outcome"].iloc[0],
        "pre_rmspe": fit.pre_rmspe,
        "pre_rmspe_pct": fit.pre_rmspe_pct,
        "optimizer_success": fit.optimizer_success,
        "pilot_actual_mean": pilot_actual,
        "pilot_synthetic_mean": pilot_synthetic,
        "pilot_effect_pct": pilot_effect,
        "post_actual_mean": post_actual,
        "post_synthetic_mean": post_synthetic,
        "post_effect_pct": post_effect,
        "post_gap_smaller_than_pilot": abs(post_effect) < abs(pilot_effect),
    }


def build_descriptives(primary: pd.DataFrame) -> pd.DataFrame:
    measures = [
        "average_speed_mph",
        "actual_peak_trips",
        "scheduled_peak_trips",
        "service_delivered_ratio",
        "total_operating_time",
    ]
    treated = primary[primary["route_unit"].isin(TREATED_UNITS)].copy()
    treated = treated[treated["policy_period"].isin(["pre", "pilot", "post"])]
    long = treated.melt(
        id_vars=["route_unit", "month", "policy_period"],
        value_vars=measures,
        var_name="measure",
        value_name="value",
    )
    summary = (
        long.groupby(["route_unit", "measure", "policy_period"])["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    pre_means = (
        summary[summary["policy_period"].eq("pre")]
        .set_index(["route_unit", "measure"])["mean"]
        .rename("pre_mean")
    )
    summary = summary.join(pre_means, on=["route_unit", "measure"])
    summary["change_from_pre"] = summary["mean"] - summary["pre_mean"]
    summary["percent_change_from_pre"] = (
        100 * summary["change_from_pre"] / summary["pre_mean"]
    )
    return summary


def run_placebos(
    primary: pd.DataFrame,
    donor_pool: pd.DataFrame,
    treated_summaries: pd.DataFrame,
) -> pd.DataFrame:
    """In-space placebos: treat each selected donor as if it were the pilot route."""
    rows: list[dict[str, Any]] = []
    speed_summaries = treated_summaries[
        treated_summaries["outcome"].eq("average_speed_mph")
    ].set_index("treated_route")
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["selected_final"],
            "donor_route",
        ].tolist()
        treated_rmspe = float(speed_summaries.loc[treated, "pre_rmspe"])
        treated_effect = float(speed_summaries.loc[treated, "pilot_effect_pct"])
        for placebo in donors:
            placebo_donors = [route for route in donors if route != placebo]
            fit = fit_synthetic(
                primary,
                placebo,
                placebo_donors,
                "average_speed_mph",
                index_to_pre_mean=False,
            )
            summary = summarize_fit(fit)
            rows.append(
                {
                    "treated_route": treated,
                    "placebo_route": placebo,
                    "pre_rmspe": summary["pre_rmspe"],
                    "pilot_effect_pct": summary["pilot_effect_pct"],
                    "passes_fit_filter": summary["pre_rmspe"]
                    <= max(5 * treated_rmspe, 0.25),
                    "treated_effect_pct": treated_effect,
                }
            )
    result = pd.DataFrame(rows)
    result["as_extreme_as_treated"] = (
        result["pilot_effect_pct"].abs() >= result["treated_effect_pct"].abs()
    )
    return result


def add_placebo_pvalues(
    summaries: pd.DataFrame, placebos: pd.DataFrame
) -> pd.DataFrame:
    summaries = summaries.copy()
    summaries["placebo_pvalue"] = np.nan
    speed_rows = summaries["outcome"].eq("average_speed_mph")
    for index, row in summaries[speed_rows].iterrows():
        valid = placebos[
            placebos["treated_route"].eq(row["treated_route"])
            & placebos["passes_fit_filter"]
        ]
        pvalue = (1 + int(valid["as_extreme_as_treated"].sum())) / (1 + len(valid))
        summaries.loc[index, "placebo_pvalue"] = pvalue
    return summaries


def run_placebo_dates(
    primary: pd.DataFrame, donor_pool: pd.DataFrame
) -> pd.DataFrame:
    """In-time placebo: train on early pre months; evaluate a fake late-pre 'pilot'."""
    fake_start = pd.Timestamp("2023-03-01")
    fake_end = PRE_END
    rows: list[dict[str, Any]] = []
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["selected_final"],
            "donor_route",
        ].tolist()
        fit = fit_synthetic(
            primary,
            treated,
            donors,
            "average_speed_mph",
            index_to_pre_mean=False,
            fit_start=PRE_START,
            fit_end=pd.Timestamp("2023-02-01"),
        )
        fake_rows = fit.monthly[fit.monthly["month"].between(fake_start, fake_end)]
        effect = 100 * (
            fake_rows["actual"].mean() - fake_rows["synthetic"].mean()
        ) / fake_rows["synthetic"].mean()
        rows.append(
            {
                "treated_route": treated,
                "fake_treatment_start": fake_start,
                "fake_treatment_end": fake_end,
                "training_months": int(
                    (
                        fit.monthly["month"].between(
                            PRE_START, pd.Timestamp("2023-02-01")
                        )
                        & fit.monthly["actual"].notna()
                    ).sum()
                ),
                "pre_rmspe": fit.pre_rmspe,
                "fake_period_effect_pct": effect,
                "optimizer_success": fit.optimizer_success,
            }
        )
    return pd.DataFrame(rows)


def run_leave_one_donor_out(
    primary: pd.DataFrame,
    donor_pool: pd.DataFrame,
    weights: pd.DataFrame,
    summaries: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    speed_weights = weights[weights["outcome"].eq("average_speed_mph")]
    speed_summary = summaries[
        summaries["outcome"].eq("average_speed_mph")
    ].set_index("treated_route")
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["selected_final"],
            "donor_route",
        ].tolist()
        positive = speed_weights.loc[
            speed_weights["treated_route"].eq(treated)
            & speed_weights["weight"].gt(0.001),
            "donor_route",
        ].tolist()
        for omitted in positive:
            reduced = [donor for donor in donors if donor != omitted]
            fit = fit_synthetic(
                primary,
                treated,
                reduced,
                "average_speed_mph",
                index_to_pre_mean=False,
            )
            summary = summarize_fit(fit)
            rows.append(
                {
                    "treated_route": treated,
                    "omitted_donor": omitted,
                    "base_effect_pct": float(
                        speed_summary.loc[treated, "pilot_effect_pct"]
                    ),
                    "leave_one_out_effect_pct": summary["pilot_effect_pct"],
                    "pre_rmspe_pct": summary["pre_rmspe_pct"],
                    "optimizer_success": summary["optimizer_success"],
                }
            )
    return pd.DataFrame(rows)


def write_results_report(
    summaries: pd.DataFrame,
    donor_pool: pd.DataFrame,
    placebos: pd.DataFrame,
    placebo_dates: pd.DataFrame,
    leave_one_out: pd.DataFrame,
) -> None:
    speed = summaries[summaries["outcome"].eq("average_speed_mph")].copy()
    service = summaries[
        summaries["outcome"].eq("actual_peak_trips_index")
    ].copy()
    placebo_date_effects = placebo_dates.set_index("treated_route")[
        "fake_period_effect_pct"
    ]
    aggregate_effect = speed["pilot_effect_pct"].mean()
    lines = [
        "# Part 1 preliminary results",
        "",
        "These are observational synthetic-control estimates, not randomized effects.",
        "The primary sample is weekday peak service; September 2023 is excluded.",
        "",
        "## Donor specification",
        "",
        "- Untreated, non-express routes with complete analysis-window data.",
        "- Same borough as the treated route.",
        "- Historical stop overlap screen using the September 6, 2023 schedule.",
        "- Up to 20 nearest routes selected using pre-pilot speed and service features.",
        "- Synthetic weights are nonnegative and sum to one.",
        "",
        "## Speed estimates",
        "",
    ]
    for row in speed.sort_values("treated_route").itertuples():
        selected = int(
            donor_pool[
                donor_pool["treated_route"].eq(row.treated_route)
                & donor_pool["selected_final"]
            ].shape[0]
        )
        sensitivity = leave_one_out[
            leave_one_out["treated_route"].eq(row.treated_route)
        ]["leave_one_out_effect_pct"]
        lines.append(
            f"- {row.treated_route}: pilot effect {row.pilot_effect_pct:+.2f}%; "
            f"pre-fit RMSPE {row.pre_rmspe_pct:.2f}% of baseline; "
            f"placebo p={row.placebo_pvalue:.3f}; leave-one-donor range "
            f"{sensitivity.min():+.2f}% to {sensitivity.max():+.2f}%; "
            f"post-resumption effect {row.post_effect_pct:+.2f}%; "
            f"pre-period fake-policy effect "
            f"{placebo_date_effects[row.treated_route]:+.2f}%; "
            f"{selected} candidate donors."
        )
    lines.extend(
        [
            "",
            f"Equal-weight mean across the five routes: {aggregate_effect:+.2f}%.",
            "",
            "A negative speed effect means the treated route was slower than its",
            "synthetic paid-fare comparison during the pilot.",
            "",
            "Only B60 combines a clear negative estimate, a stable donor sensitivity",
            "range, a near-minimum placebo p-value, and reversal after fares resumed.",
            "Q4 remains negative under donor deletion but does not reverse after the",
            "pilot and is not unusual relative to its route placebos.",
            "",
            "## Actual peak-trip estimates",
            "",
        ]
    )
    for row in service.sort_values("treated_route").itertuples():
        quality = (
            "poor pre-fit; do not interpret"
            if row.pre_rmspe_pct > 10
            else "usable pre-fit"
        )
        lines.append(
            f"- {row.treated_route}: {row.pilot_effect_pct:+.2f}% relative to "
            f"synthetic; pre-fit RMSPE {row.pre_rmspe_pct:.2f}% ({quality})."
        )
    lines.extend(
        [
            "",
            "These service estimates describe changes in peak trips. They do not",
            "identify ridership demand and are not reliability outcomes.",
            "",
            "## Interpretation limits",
            "",
            "- Donor selection and all matching variables use pre-pilot information.",
            "- Placebo p-values are descriptive and based on a small donor set.",
            "- Route-level APC data cannot identify full-pilot ridership effects.",
            "- Service estimates are separate outcomes, not reliability measures.",
            "- The fixed-service structural adjustment has not yet been estimated.",
            "",
        ]
    )
    (REPORT_DIR / "PART1_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # Writes final_donor_pool.csv + part1_synthetic_*.csv and PART1_RESULTS.md.
    parser = argparse.ArgumentParser(description="Estimate Part 1 synthetic controls")
    parser.add_argument("--refresh", action="store_true", help="Refresh route-stop data")
    args = parser.parse_args()
    ensure_directories()

    primary = load_primary_panel(PROCESSED_DIR / "route_month_period_panel.csv")
    with CachedSocrataClient(RAW_DIR) as client:
        stop_rows = fetch_historical_route_stops(client, refresh=args.refresh)
    stop_sets = build_stop_sets(stop_rows)
    donor_pool = freeze_donor_pool(primary, stop_sets)
    descriptives = build_descriptives(primary)

    fits: list[SyntheticFit] = []
    summary_rows: list[dict[str, Any]] = []
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated)
            & donor_pool["selected_final"],
            "donor_route",
        ].tolist()
        for outcome, indexed in OUTCOMES.items():
            fit = fit_synthetic(
                primary,
                treated,
                donors,
                outcome,
                index_to_pre_mean=indexed,
            )
            fits.append(fit)
            summary_rows.append(summarize_fit(fit))

    monthly = pd.concat([fit.monthly for fit in fits], ignore_index=True)
    weights = pd.concat([fit.weights for fit in fits], ignore_index=True)
    summaries = pd.DataFrame(summary_rows)
    placebos = run_placebos(primary, donor_pool, summaries)
    summaries = add_placebo_pvalues(summaries, placebos)
    placebo_dates = run_placebo_dates(primary, donor_pool)
    leave_one_out = run_leave_one_donor_out(
        primary, donor_pool, weights, summaries
    )

    donor_pool.to_csv(PROCESSED_DIR / "final_donor_pool.csv", index=False)
    descriptives.to_csv(PROCESSED_DIR / "part1_descriptive.csv", index=False)
    monthly.to_csv(PROCESSED_DIR / "part1_synthetic_monthly.csv", index=False)
    weights.to_csv(PROCESSED_DIR / "part1_synthetic_weights.csv", index=False)
    summaries.to_csv(PROCESSED_DIR / "part1_synthetic_summary.csv", index=False)
    placebos.to_csv(PROCESSED_DIR / "part1_placebos.csv", index=False)
    placebo_dates.to_csv(PROCESSED_DIR / "part1_placebo_dates.csv", index=False)
    leave_one_out.to_csv(
        PROCESSED_DIR / "part1_leave_one_donor_out.csv", index=False
    )

    diagnostics = {
        "selected_donors": donor_pool.groupby("treated_route")["selected_final"]
        .sum()
        .astype(int)
        .to_dict(),
        "spillover_exclusions": donor_pool.groupby("treated_route")[
            "spillover_excluded"
        ]
        .sum()
        .astype(int)
        .to_dict(),
        "optimizer_failures": int((~summaries["optimizer_success"]).sum()),
        "speed_pre_fit_above_5_percent": summaries.loc[
            summaries["outcome"].eq("average_speed_mph")
            & summaries["pre_rmspe_pct"].gt(5),
            "treated_route",
        ].tolist(),
        "outcomes_with_pre_fit_above_10_percent": summaries.loc[
            summaries["pre_rmspe_pct"].gt(10),
            ["treated_route", "outcome"],
        ].to_dict(orient="records"),
        "placebo_date_effects_pct": placebo_dates.set_index("treated_route")[
            "fake_period_effect_pct"
        ].to_dict(),
        "leave_one_out_effect_ranges_pct": {
            route: {
                "min": float(group["leave_one_out_effect_pct"].min()),
                "max": float(group["leave_one_out_effect_pct"].max()),
            }
            for route, group in leave_one_out.groupby("treated_route")
        },
        "reliability_outcomes_included": False,
        "ridership_effect_estimated": False,
    }
    (REPORT_DIR / "part1_estimation_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2), encoding="utf-8"
    )
    write_results_report(
        summaries, donor_pool, placebos, placebo_dates, leave_one_out
    )
    print(summaries.to_string(index=False))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
