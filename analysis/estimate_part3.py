"""Build Part 3 route-level break-even frontiers and sensitivity outputs."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from analysis.config import PROCESSED_DIR, REPORT_DIR, ensure_directories


SYSTEM_RIDERSHIP_CHANGE = 0.06
SYSTEM_RIDERSHIP_CHANGES = (0.03, 0.06, 0.09)
AGGREGATE_RIDERSHIP_GROWTH = 0.30
AGGREGATE_DWELL_GROWTH = 0.07
AGGREGATE_DWELL_GROWTHS = (0.04, 0.07, 0.10)
SYSTEM_DWELL_GROWTH = 0.01
PSTAR_TO_ACTUAL_FARE = (0.50, 0.75, 1.00, 1.25, 1.50)
FISCAL_SHADOW_COST = (0.00, 0.05, 0.10, 0.15, 0.25)
TIME_COST_CHANGE_SHARE = (-0.10, -0.05, 0.00, 0.05, 0.10)
CROWDING_PENALTY_RATIO = (0.00, 0.025, 0.05, 0.10)
PASSENGER_DWELL_SHARES = (0.30, 0.40, 0.50, 0.60, 0.80)
BOARDING_GAINS = (0.00, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20)
RESOURCE_COST_SHARES = (0.00, 0.25, 0.50, 0.75, 1.00)
PILOT_START_DATE = dt.date(2023, 9, 24)
PILOT_END_DATE = dt.date(2024, 8, 31)
EXACT_PILOT_WEEKDAYS = sum(
    (PILOT_START_DATE + dt.timedelta(days=offset)).weekday() < 5
    for offset in range((PILOT_END_DATE - PILOT_START_DATE).days + 1)
)
BOARDING_DENOMINATOR_CONVENTIONS = (
    ("exact_pilot_calendar_weekdays", EXACT_PILOT_WEEKDAYS),
    ("standard_annual_weekdays", 260),
)

# Official MTA school-month weekday APC totals and evaluation costs.
# Bx18 combines A/B branches; S46/S96 is the joint pilot route unit.
ROUTE_INPUTS = (
    {"route": "B60", "display_route": "B60", "pre_ridership": 10_081,
     "pilot_ridership": 13_545, "total_cost_millions": 4.787,
     "farebox_loss_millions": 2.760},
    {"route": "BX18AB", "display_route": "Bx18A/B", "pre_ridership": 4_703,
     "pilot_ridership": 6_072, "total_cost_millions": 1.269,
     "farebox_loss_millions": 0.722},
    {"route": "M116", "display_route": "M116", "pre_ridership": 10_424,
     "pilot_ridership": 13_435, "total_cost_millions": 3.914,
     "farebox_loss_millions": 2.831},
    {"route": "Q4", "display_route": "Q4", "pre_ridership": 10_762,
     "pilot_ridership": 14_506, "total_cost_millions": 3.865,
     "farebox_loss_millions": 2.987},
    {"route": "S46_S96", "display_route": "S46/S96", "pre_ridership": 8_228,
     "pilot_ridership": 10_074, "total_cost_millions": 2.641,
     "farebox_loss_millions": 1.579},
)


def adjusted_ridership_ratio(
    pre_ridership: float,
    pilot_ridership: float,
    system_change: float = SYSTEM_RIDERSHIP_CHANGE,
) -> float:
    """Pilot/pre ridership ratio divided by the contemporaneous system ratio."""
    if pre_ridership <= 0 or pilot_ridership <= 0 or system_change <= -1:
        raise ValueError("Ridership must be positive and system_change must exceed -1.")
    return (pilot_ridership / pre_ridership) / (1 + system_change)


def aggregate_boarding_gain(
    relative_ridership: float,
    relative_dwell: float,
    passenger_dwell_share: float,
) -> float:
    """Conditionally infer Delta/delta_P from aggregate dwell and ridership growth."""
    if relative_ridership <= 0 or relative_dwell <= 0:
        raise ValueError("Relative ridership and dwell must be positive.")
    if not 0 < passenger_dwell_share <= 1:
        raise ValueError("passenger_dwell_share must be in (0, 1].")
    return 1 - (
        relative_dwell - 1 + passenger_dwell_share
    ) / (passenger_dwell_share * relative_ridership)


def approximate_gain_threshold(
    ridership_ratio: float,
    pstar_to_actual_fare: float = 1.0,
    time_cost_change_share: float = 0.0,
) -> float:
    """Return eta/2 for exponential demand; p0 is not assumed optimal."""
    if ridership_ratio <= 0 or pstar_to_actual_fare <= 0:
        raise ValueError("Ratios must be positive.")
    if time_cost_change_share >= 1:
        raise ValueError("time_cost_change_share must be less than one.")
    eta = (
        pstar_to_actual_fare
        * math.log(ridership_ratio)
        / (1 - time_cost_change_share)
    )
    return eta / 2


def required_boarding_gain(
    ridership_ratio: float,
    pstar_to_actual_fare: float = 1.0,
    fiscal_shadow_cost: float = 0.0,
    time_cost_change_share: float = 0.0,
    crowding_penalty_ratio: float = 0.0,
) -> dict[str, float]:
    """Return separately inspectable first-order mechanism and crowding frontiers."""
    if fiscal_shadow_cost < 0 or crowding_penalty_ratio < 0:
        raise ValueError("Fiscal and crowding costs must be nonnegative.")
    eta = 2 * approximate_gain_threshold(
        ridership_ratio, pstar_to_actual_fare, time_cost_change_share
    )
    mechanism = (1 + fiscal_shadow_cost) * eta / 2
    crowding = crowding_penalty_ratio / 2
    return {
        "eta": eta,
        "mechanism_required_gain": mechanism,
        "crowding_required_gain_increment": crowding,
        "total_required_gain": mechanism + crowding,
    }


def maximum_fiscal_shadow_cost(
    assumed_boarding_gain: float,
    ridership_ratio: float,
    pstar_to_actual_fare: float = 1.0,
    time_cost_change_share: float = 0.0,
) -> float:
    """Maximum lambda supported by an assumed gain on the primary frontier."""
    eta = 2 * approximate_gain_threshold(
        ridership_ratio, pstar_to_actual_fare, time_cost_change_share
    )
    if eta <= 0:
        return math.nan
    return 2 * assumed_boarding_gain / eta - 1


def dwell_share_threshold(
    relative_ridership: float,
    relative_dwell: float,
    required_gain: float,
) -> dict[str, float | str | None]:
    """Minimum dwell share from the brief, with explicit domain diagnostics."""
    if relative_ridership <= 0 or relative_dwell <= 0:
        raise ValueError("Relative ridership and dwell must be positive.")
    denominator = relative_ridership * (1 - required_gain) - 1
    numerator = relative_dwell - 1
    if denominator <= 0:
        return {
            "minimum_passenger_dwell_share": None,
            "numerator": numerator,
            "denominator": denominator,
            "status": "undefined_nonpositive_denominator",
        }
    threshold = numerator / denominator
    if threshold <= 0:
        status = "no_positive_share_required"
        threshold = 0.0
    elif threshold > 1:
        status = "above_feasible_share"
    else:
        status = "within_feasible_share"
    return {
        "minimum_passenger_dwell_share": threshold,
        "numerator": numerator,
        "denominator": denominator,
        "status": status,
    }


def exact_exponential_screen(
    ridership_ratio: float,
    pstar_to_actual_fare: float,
    fiscal_shadow_cost: float,
    time_cost_change_share: float,
    crowding_penalty_ratio: float = 0.0,
) -> dict[str, float | bool]:
    """Retained equal-grid diagnostic; it has no probability interpretation."""
    frontier = required_boarding_gain(
        ridership_ratio,
        pstar_to_actual_fare,
        fiscal_shadow_cost,
        time_cost_change_share,
        crowding_penalty_ratio,
    )
    eta = frontier["eta"]
    omega_p0 = eta / pstar_to_actual_fare
    q_ratio = ridership_ratio * math.exp(
        omega_p0 * (pstar_to_actual_fare - 1)
    )
    required_q_ratio = 1 + (1 + fiscal_shadow_cost) * eta + crowding_penalty_ratio
    return {
        "eta": eta,
        "q_free_over_q_optimal_paid": q_ratio,
        "required_q_ratio": required_q_ratio,
        "free_fare_preferred": q_ratio >= required_q_ratio,
    }


def classify_interval(
    empirical_low: float,
    empirical_high: float,
    threshold_low: float,
    threshold_high: float,
) -> str:
    if empirical_low > empirical_high or threshold_low > threshold_high:
        raise ValueError("Interval lower bounds cannot exceed upper bounds.")
    if empirical_low >= threshold_high:
        return "robustly_fare_free"
    if empirical_high < threshold_low:
        return "robustly_positive_fare"
    return "indeterminate"


def classify_scenarios(results: Iterable[bool]) -> str:
    values = list(results)
    if not values:
        raise ValueError("At least one scenario is required.")
    if all(values):
        return "robustly_fare_free"
    if not any(values):
        return "robustly_positive_fare"
    return "indeterminate"


def select_output_path(part2_gates: dict[str, Any]) -> dict[str, Any]:
    """Make the Part 2 stop-rule decision materially control Part 3 output."""
    decision = str(part2_gates.get("decision", "unknown"))
    action = str(part2_gates.get("part3_action", "unknown"))
    valid_pairs = {
        "use_point_mechanism_estimate": "report_proxy_point_estimate",
        "use_bounds_and_break_even_frontiers":
            "prefer_bounds_over_point_estimate",
    }
    if action not in valid_pairs:
        raise ValueError(f"Unsupported Part 3 action: {action}")
    if decision != valid_pairs[action]:
        raise ValueError(
            f"Inconsistent Part 2 decision/action pair: {decision} / {action}"
        )
    if action == "use_point_mechanism_estimate":
        point = part2_gates.get("part3_point_boarding_gain")
        if point is None:
            return {
                "decision": decision,
                "action": action,
                "output_path": "estimate_based_comparison_unavailable",
                "point_classification_suppressed": True,
                "reason": "Part 2 selected a point path but supplied no structural gain.",
            }
        return {
            "decision": decision,
            "action": action,
            "output_path": "estimate_based_comparison",
            "point_classification_suppressed": False,
            "point_boarding_gain": float(point),
            "point_boarding_gain_low": float(
                part2_gates.get("part3_point_boarding_gain_low", point)
            ),
            "point_boarding_gain_high": float(
                part2_gates.get("part3_point_boarding_gain_high", point)
            ),
        }
    return {
        "decision": decision,
        "action": action,
        "output_path": "bounds_and_break_even_frontiers",
        "point_classification_suppressed": True,
        "reason": "Part 2 stop-rule gates do not support a point mechanism estimate.",
    }


def _aggregate_ratios(
    system_growth: float = SYSTEM_RIDERSHIP_CHANGE,
    dwell_growth: float = AGGREGATE_DWELL_GROWTH,
) -> tuple[float, float]:
    return (
        (1 + AGGREGATE_RIDERSHIP_GROWTH) / (1 + system_growth),
        (1 + dwell_growth) / (1 + SYSTEM_DWELL_GROWTH),
    )


def _aggregate_gain_table() -> pd.DataFrame:
    rho_n, rho_d = _aggregate_ratios()
    return pd.DataFrame(
        [
            {
                "passenger_dependent_dwell_share": share,
                "relative_ridership": rho_n,
                "relative_dwell": rho_d,
                "implied_boarding_gain": aggregate_boarding_gain(
                    rho_n, rho_d, share
                ),
            }
            for share in PASSENGER_DWELL_SHARES
        ]
    )


def build_frontiers() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gain_rows: list[dict[str, Any]] = []
    fiscal_rows: list[dict[str, Any]] = []
    crowding_rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        ratio = adjusted_ridership_ratio(
            route["pre_ridership"], route["pilot_ridership"]
        )
        for pstar, time_change, fiscal in itertools.product(
            PSTAR_TO_ACTUAL_FARE, TIME_COST_CHANGE_SHARE, FISCAL_SHADOW_COST
        ):
            frontier = required_boarding_gain(
                ratio, pstar, fiscal, time_change
            )
            gain_rows.append({
                "route": route["route"], "display_route": route["display_route"],
                "adjusted_ridership_ratio": ratio,
                "pstar_to_actual_fare": pstar,
                "time_cost_change_share_of_fare": time_change,
                "fiscal_shadow_cost": fiscal, **frontier,
            })
            for crowding in CROWDING_PENALTY_RATIO:
                crowded = required_boarding_gain(
                    ratio, pstar, fiscal, time_change, crowding
                )
                crowding_rows.append({
                    "route": route["route"],
                    "display_route": route["display_route"],
                    "pstar_to_actual_fare": pstar,
                    "time_cost_change_share_of_fare": time_change,
                    "fiscal_shadow_cost": fiscal,
                    "crowding_penalty_ratio": crowding,
                    **crowded,
                })
        for pstar, time_change, gain in itertools.product(
            PSTAR_TO_ACTUAL_FARE, TIME_COST_CHANGE_SHARE, BOARDING_GAINS
        ):
            raw_max_lambda = maximum_fiscal_shadow_cost(
                gain, ratio, pstar, time_change
            )
            feasible = raw_max_lambda >= 0
            fiscal_rows.append({
                "route": route["route"], "display_route": route["display_route"],
                "pstar_to_actual_fare": pstar,
                "time_cost_change_share_of_fare": time_change,
                "assumed_boarding_gain": gain,
                "maximum_fiscal_shadow_cost":
                    raw_max_lambda if feasible else math.nan,
                "fiscal_tolerance_feasible": feasible,
            })
    return (
        pd.DataFrame(gain_rows),
        pd.DataFrame(fiscal_rows),
        pd.DataFrame(crowding_rows),
    )


def build_integrated_sensitivity() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        route_ratio = adjusted_ridership_ratio(
            route["pre_ridership"], route["pilot_ridership"]
        )
        for (
            share,
            system_growth,
            dwell_growth,
            pstar,
            fiscal,
            time_change,
            crowding,
        ) in (
            itertools.product(
                PASSENGER_DWELL_SHARES,
                SYSTEM_RIDERSHIP_CHANGES,
                AGGREGATE_DWELL_GROWTHS,
                PSTAR_TO_ACTUAL_FARE,
                FISCAL_SHADOW_COST,
                TIME_COST_CHANGE_SHARE,
                CROWDING_PENALTY_RATIO,
            )
        ):
            rho_n, rho_d = _aggregate_ratios(system_growth, dwell_growth)
            gain = aggregate_boarding_gain(rho_n, rho_d, share)
            frontier = required_boarding_gain(
                route_ratio, pstar, fiscal, time_change, crowding
            )
            rows.append({
                "route": route["route"],
                "display_route": route["display_route"],
                "passenger_dependent_dwell_share": share,
                "counterfactual_system_ridership_growth": system_growth,
                "aggregate_dwell_growth": dwell_growth,
                "system_dwell_growth": SYSTEM_DWELL_GROWTH,
                "aggregate_relative_ridership": rho_n,
                "aggregate_relative_dwell": rho_d,
                "pstar_to_actual_fare": pstar,
                "fiscal_shadow_cost": fiscal,
                "time_cost_change_share_of_fare": time_change,
                "crowding_penalty_ratio": crowding,
                "implied_boarding_gain": gain,
                **frontier,
                "mechanism_fiscal_margin_before_crowding":
                    gain - frontier["mechanism_required_gain"],
                "total_margin_after_crowding":
                    gain - frontier["total_required_gain"],
            })
    return pd.DataFrame(rows)


def build_route_thresholds() -> pd.DataFrame:
    rho_n, rho_d = _aggregate_ratios()
    reference_gain = aggregate_boarding_gain(rho_n, rho_d, 0.50)
    rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        ratio = adjusted_ridership_ratio(
            route["pre_ridership"], route["pilot_ridership"]
        )
        required = required_boarding_gain(ratio)["mechanism_required_gain"]
        dwell = dwell_share_threshold(rho_n, rho_d, required)
        raw_max_lambda = maximum_fiscal_shadow_cost(reference_gain, ratio)
        rows.append({
            **route,
            "adjusted_ridership_ratio": ratio,
            "benchmark_required_boarding_gain": required,
            "benchmark_minimum_passenger_dwell_share": dwell[
                "minimum_passenger_dwell_share"
            ],
            "dwell_share_threshold_status": dwell["status"],
            "reference_implied_gain_at_50pct_dwell_share": reference_gain,
            "maximum_fiscal_shadow_cost_at_reference_gain":
                raw_max_lambda if raw_max_lambda >= 0 else math.nan,
            "fiscal_tolerance_feasible_at_reference_gain":
                raw_max_lambda >= 0,
        })
    return pd.DataFrame(rows)


def build_estimate_comparison(
    thresholds: pd.DataFrame,
    decision_path: dict[str, Any],
) -> pd.DataFrame:
    """Emit point comparisons only when Part 2 explicitly authorizes that path."""
    rows: list[dict[str, Any]] = []
    point_available = decision_path["output_path"] == "estimate_based_comparison"
    for _, route in thresholds.iterrows():
        required = float(route["benchmark_required_boarding_gain"])
        if point_available:
            low = float(decision_path["point_boarding_gain_low"])
            high = float(decision_path["point_boarding_gain_high"])
            point = float(decision_path["point_boarding_gain"])
            comparison = classify_interval(low, high, required, required)
        else:
            low = high = point = None
            comparison = "suppressed_by_part2_decision"
        rows.append({
            "route": route["route"],
            "display_route": route["display_route"],
            "part2_output_path": decision_path["output_path"],
            "point_boarding_gain": point,
            "point_boarding_gain_low": low,
            "point_boarding_gain_high": high,
            "benchmark_required_boarding_gain": required,
            "estimate_based_comparison": comparison,
        })
    return pd.DataFrame(rows)


def build_cost_effectiveness() -> pd.DataFrame:
    """Descriptive cost per incremental boarding under two day conventions."""
    rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        raw_daily_boardings = route["pilot_ridership"] - route["pre_ridership"]
        adjusted_daily_boardings = (
            route["pilot_ridership"]
            - route["pre_ridership"] * (1 + SYSTEM_RIDERSHIP_CHANGE)
        )
        total = route["total_cost_millions"] * 1_000_000
        farebox = route["farebox_loss_millions"] * 1_000_000
        nonfarebox = total - farebox
        for (
            denominator_convention,
            boarding_days,
        ), resource_share in itertools.product(
            BOARDING_DENOMINATOR_CONVENTIONS, RESOURCE_COST_SHARES
        ):
            raw_boardings = raw_daily_boardings * boarding_days
            adjusted_boardings = adjusted_daily_boardings * boarding_days
            rows.append({
                "route": route["route"],
                "display_route": route["display_route"],
                "boarding_denominator_convention": denominator_convention,
                "boarding_days": boarding_days,
                "pilot_window_start": PILOT_START_DATE.isoformat(),
                "pilot_window_end": PILOT_END_DATE.isoformat(),
                "raw_incremental_weekday_boardings_per_day":
                    raw_daily_boardings,
                "system_adjusted_incremental_weekday_boardings_per_day":
                    adjusted_daily_boardings,
                "raw_incremental_boardings": raw_boardings,
                "system_adjusted_incremental_boardings": adjusted_boardings,
                "reported_total_cost": total,
                "farebox_loss_transfer": farebox,
                "reported_nonfarebox_cost": nonfarebox,
                "reported_cost_per_raw_incremental_boarding":
                    total / raw_boardings,
                "reported_cost_per_system_adjusted_incremental_boarding":
                    total / adjusted_boardings,
                "farebox_loss_per_system_adjusted_incremental_boarding":
                    farebox / adjusted_boardings,
                "nonfarebox_real_resource_share": resource_share,
                "real_resource_cost_sensitivity": nonfarebox * resource_share,
                "real_resource_cost_per_system_adjusted_incremental_boarding":
                    nonfarebox * resource_share / adjusted_boardings,
                "farebox_treatment":
                    "fiscal transfer; excluded from real-resource cost",
                "metric_scope":
                    "descriptive cost per boarding, not cost per unique rider",
            })
    return pd.DataFrame(rows)


def _margin(
    route: dict[str, Any],
    share: float = 0.50,
    system_growth: float = SYSTEM_RIDERSHIP_CHANGE,
    dwell_growth: float = AGGREGATE_DWELL_GROWTH,
    pstar: float = 1.0,
    fiscal: float = 0.10,
    time_change: float = 0.0,
    crowding: float = 0.0,
) -> float:
    rho_n, rho_d = _aggregate_ratios(system_growth, dwell_growth)
    gain = aggregate_boarding_gain(rho_n, rho_d, share)
    ratio = adjusted_ridership_ratio(
        route["pre_ridership"], route["pilot_ridership"]
    )
    required = required_boarding_gain(
        ratio, pstar, fiscal, time_change, crowding
    )["total_required_gain"]
    return gain - required


def build_value_of_information() -> pd.DataFrame:
    """One-at-a-time margin ranges; these are sensitivity importance, not variance."""
    ranges = {
        "passenger_dependent_dwell_share": ("share", PASSENGER_DWELL_SHARES),
        "counterfactual_system_ridership_growth":
            ("system_growth", SYSTEM_RIDERSHIP_CHANGES),
        "aggregate_dwell_growth": ("dwell_growth", AGGREGATE_DWELL_GROWTHS),
        "pstar_to_actual_fare": ("pstar", PSTAR_TO_ACTUAL_FARE),
        "fiscal_shadow_cost": ("fiscal", FISCAL_SHADOW_COST),
        "measured_time_cost_change": ("time_change", TIME_COST_CHANGE_SHARE),
        "crowding_penalty": ("crowding", CROWDING_PENALTY_RATIO),
    }
    rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        route_rows: list[dict[str, Any]] = []
        for input_name, (argument, values) in ranges.items():
            margins = [_margin(route, **{argument: value}) for value in values]
            route_rows.append({
                "route": route["route"],
                "display_route": route["display_route"],
                "uncertain_input": input_name,
                "minimum_frontier_margin": min(margins),
                "maximum_frontier_margin": max(margins),
                "one_at_a_time_margin_range": max(margins) - min(margins),
                "changes_break_even_sign": min(margins) <= 0 <= max(margins),
                "interpretation":
                    "Sensitivity importance only; not statistical uncertainty",
            })
        ordered = sorted(
            route_rows,
            key=lambda row: row["one_at_a_time_margin_range"],
            reverse=True,
        )
        for rank, row in enumerate(ordered, start=1):
            row["sensitivity_importance_rank"] = rank
            rows.append(row)
    return pd.DataFrame(rows)


def build_secondary_grid_diagnostic() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for route in ROUTE_INPUTS:
        ratio = adjusted_ridership_ratio(
            route["pre_ridership"], route["pilot_ridership"]
        )
        values = []
        for pstar, fiscal, time_change, crowding in itertools.product(
            PSTAR_TO_ACTUAL_FARE,
            FISCAL_SHADOW_COST,
            TIME_COST_CHANGE_SHARE,
            CROWDING_PENALTY_RATIO,
        ):
            values.append(bool(exact_exponential_screen(
                ratio, pstar, fiscal, time_change, crowding
            )["free_fare_preferred"]))
        rows.append({
            "route": route["route"],
            "display_route": route["display_route"],
            "equal_grid_pass_share_diagnostic": sum(values) / len(values),
            "grid_cells": len(values),
            "weighting": "equal computational grid; not a probability",
            "role": "secondary diagnostic only",
        })
    return pd.DataFrame(rows)


def build_sensitivity_grid() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compatibility wrapper returning integrated grid, thresholds, aggregate gain."""
    return (
        build_integrated_sensitivity(),
        build_route_thresholds(),
        _aggregate_gain_table(),
    )


def _percent(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def write_report(
    thresholds: pd.DataFrame,
    voi: pd.DataFrame,
    decision_path: dict[str, Any],
) -> None:
    bounds_path = decision_path["output_path"] == "bounds_and_break_even_frontiers"
    lines = [
        "# Part 3 break-even frontiers and route sensitivity",
        "",
        "## Decision path",
        "",
        f"Part 2 selected `{decision_path['decision']}` and "
        f"`{decision_path['action']}`. Part 3 therefore uses the "
        f"`{decision_path['output_path']}` output path.",
        "",
    ]
    if bounds_path:
        lines.extend([
            "Point route classification is suppressed. The mechanism is partially",
            "identified, so the core outputs are route-specific break-even frontiers,",
            "conditional dwell-share thresholds, and fiscal tolerance curves.",
        ])
    elif decision_path["output_path"] == "estimate_based_comparison":
        lines.extend([
            "Part 2 supplied a structural point boarding-gain estimate and interval.",
            "The estimate-based comparison is shown alongside, not in place of,",
            "the sensitivity frontiers.",
        ])
    else:
        lines.extend([
            "Point classification is suppressed because the requested point path did",
            "not supply a structural boarding-gain estimate.",
        ])
    lines.extend([
        "",
        "## Benchmark route frontiers",
        "",
        "Benchmark: p*/p0=1, measured time-cost change=0, lambda=0. The actual",
        "fare is not assumed optimal. Lower mechanism thresholds and greater fiscal",
        "tolerance are different dimensions; this table is not a route ranking.",
        "",
        "| Route | Adjusted QF/Q0 | Required boarding gain | Minimum passenger dwell share | "
        "Max lambda at aggregate 50% dwell-share gain |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for _, row in thresholds.iterrows():
        dwell = row["benchmark_minimum_passenger_dwell_share"]
        dwell_text = "undefined" if pd.isna(dwell) else _percent(float(dwell))
        fiscal_text = (
            _percent(row["maximum_fiscal_shadow_cost_at_reference_gain"])
            if row["fiscal_tolerance_feasible_at_reference_gain"]
            else "infeasible"
        )
        lines.append(
            f"| {row['display_route']} | {row['adjusted_ridership_ratio']:.3f} | "
            f"{_percent(row['benchmark_required_boarding_gain'])} | {dwell_text} | "
            f"{fiscal_text} |"
        )
    top_inputs = (
        voi.sort_values(["route", "sensitivity_importance_rank"])
        .groupby("display_route", sort=False)
        .first()
        .reset_index()
    )
    lines.extend([
        "",
        "The dwell-share threshold is a conditional diagnostic from the aggregate",
        "MTA dwell/ridership calculation, not an estimate for the route. Full files",
        "show required gain versus lambda, maximum lambda versus assumed gain, and",
        "sensitivity to p*/p0. Crowding is in a separate frontier file.",
        "",
        "## Integrated uncertainty and value of information",
        "",
        "The integrated sensitivity crosses passenger dwell share, system ridership",
        "growth, aggregate dwell growth, p*/p0, fiscal shadow cost, measured",
        "time-cost change, and every configured crowding level. It reports the",
        "mechanism/fiscal margin before crowding and total margin after crowding.",
        "One-at-a-time margin ranges identify measurement priorities; they are not",
        "sampling variances or probabilities.",
        "",
    ])
    for _, row in top_inputs.iterrows():
        lines.append(
            f"- {row['display_route']}: largest one-at-a-time margin range is "
            f"`{row['uncertain_input']}` ({_percent(row['one_at_a_time_margin_range'])})."
        )
    lines.extend([
        "",
        "## Cost and transfer treatment",
        "",
        "Reported total cost, farebox loss per system-adjusted incremental boarding,",
        "and cost per incremental boarding are descriptive, not per unique rider.",
        f"Daily weekday boarding increments use both the {EXACT_PILOT_WEEKDAYS}",
        f"calendar weekdays in {PILOT_START_DATE.isoformat()} through",
        f"{PILOT_END_DATE.isoformat()} and a 260-weekday annual convention.",
        "These are denominator sensitivities, not audited lifecycle estimates.",
        "Farebox loss is treated as a transfer, not a real resource cost. A separate",
        "file varies the real-resource share of reported non-farebox cost from 0%",
        "to 100%; lambda separately values foregone revenue.",
        "",
        "## Secondary equal-grid diagnostic",
        "",
        "The retained exact-grid pass share is a secondary computational diagnostic",
        "under equal weighting. It is not a probability, chance, or headline result.",
        "",
        "## Maintained decisions and limits",
        "",
        "- Reliability remains excluded.",
        "- Alighting time per passenger remains unchanged by assumption.",
        "- Crowding is a separate sensitivity frontier, not part of the primary result.",
        "- Aggregate dwell evidence cannot identify route-specific boarding gains.",
        "- Route APC changes are before/during comparisons adjusted for system growth.",
        "- Sensitivity-range endpoints are assumption-driven, not identified bounds.",
        "- The exponential-demand and local paid-time-cost approximations remain",
        "  conditional modeling assumptions.",
        "",
        "No unconditional route ranking is supported. The useful comparison is which",
        "routes have lower mechanism thresholds versus which tolerate more fiscal",
        "cost, without treating either dimension as decisive.",
        "",
    ])
    (REPORT_DIR / "PART3_RESULTS.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part2-gates",
        default=str(PROCESSED_DIR / "part2_validation_gates.json"),
    )
    args = parser.parse_args()
    ensure_directories()
    with open(args.part2_gates, encoding="utf-8") as handle:
        gates = json.load(handle)
    decision_path = select_output_path(gates)

    frontiers, fiscal_tolerance, crowding = build_frontiers()
    integrated = build_integrated_sensitivity()
    thresholds = build_route_thresholds()
    estimate_comparison = build_estimate_comparison(thresholds, decision_path)
    aggregate = _aggregate_gain_table()
    costs = build_cost_effectiveness()
    voi = build_value_of_information()
    diagnostic = build_secondary_grid_diagnostic()

    outputs: dict[str, pd.DataFrame] = {
        "part3_break_even_frontiers.csv": frontiers,
        "part3_fiscal_tolerance.csv": fiscal_tolerance,
        "part3_crowding_frontier.csv": crowding,
        "part3_integrated_sensitivity.csv": integrated,
        "part3_route_thresholds.csv": thresholds,
        "part3_estimate_comparison.csv": estimate_comparison,
        "part3_aggregate_boarding_gain.csv": aggregate,
        "part3_cost_effectiveness.csv": costs,
        "part3_value_of_information.csv": voi,
        "part3_equal_grid_diagnostic.csv": diagnostic,
    }
    for filename, frame in outputs.items():
        frame.to_csv(PROCESSED_DIR / filename, index=False)

    assumptions = {
        **decision_path,
        "system_ridership_change": SYSTEM_RIDERSHIP_CHANGE,
        "system_ridership_growth_sensitivity": list(SYSTEM_RIDERSHIP_CHANGES),
        "aggregate_ridership_growth": AGGREGATE_RIDERSHIP_GROWTH,
        "aggregate_dwell_growth_sensitivity": list(AGGREGATE_DWELL_GROWTHS),
        "system_dwell_growth": SYSTEM_DWELL_GROWTH,
        "pstar_to_actual_fare": list(PSTAR_TO_ACTUAL_FARE),
        "fiscal_shadow_cost": list(FISCAL_SHADOW_COST),
        "time_cost_change_share_of_fare": list(TIME_COST_CHANGE_SHARE),
        "crowding_penalty_ratio": list(CROWDING_PENALTY_RATIO),
        "passenger_dependent_dwell_share": list(PASSENGER_DWELL_SHARES),
        "pilot_window_start": PILOT_START_DATE.isoformat(),
        "pilot_window_end": PILOT_END_DATE.isoformat(),
        "boarding_denominator_conventions": {
            name: days for name, days in BOARDING_DENOMINATOR_CONVENTIONS
        },
        "reliability_included": False,
        "alighting_time_per_passenger_unchanged": True,
        "crowding_treatment": "separate sensitivity frontier",
        "farebox_treatment": "fiscal transfer, not a real resource cost",
        "pstar_treatment": "sensitivity; actual fare is not assumed optimal",
        "equal_grid_interpretation": "secondary diagnostic, not probability",
    }
    Path(PROCESSED_DIR / "part3_assumptions.json").write_text(
        json.dumps(assumptions, indent=2), encoding="utf-8"
    )
    write_report(thresholds, voi, decision_path)
    print(json.dumps({
        "output_path": decision_path["output_path"],
        "point_classification_suppressed":
            decision_path["point_classification_suppressed"],
        "routes": thresholds[[
            "route", "benchmark_required_boarding_gain",
            "benchmark_minimum_passenger_dwell_share",
            "maximum_fiscal_shadow_cost_at_reference_gain",
            "fiscal_tolerance_feasible_at_reference_gain",
        ]].to_dict(orient="records"),
    }, indent=2))


if __name__ == "__main__":
    main()
