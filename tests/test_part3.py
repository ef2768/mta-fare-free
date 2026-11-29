from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from analysis.config import PROCESSED_DIR, REPORT_DIR
from analysis.estimate_part3 import (
    BOARDING_DENOMINATOR_CONVENTIONS,
    CROWDING_PENALTY_RATIO,
    adjusted_ridership_ratio,
    aggregate_boarding_gain,
    approximate_gain_threshold,
    build_cost_effectiveness,
    build_estimate_comparison,
    build_frontiers,
    build_sensitivity_grid,
    build_value_of_information,
    classify_interval,
    classify_scenarios,
    dwell_share_threshold,
    exact_exponential_screen,
    maximum_fiscal_shadow_cost,
    required_boarding_gain,
    select_output_path,
)


def test_adjusted_ridership_ratio_removes_system_growth() -> None:
    ratio = adjusted_ridership_ratio(100, 134, system_change=0.06)
    assert ratio == pytest.approx(1.34 / 1.06)


def test_aggregate_boarding_gain_matches_presentation_formula() -> None:
    relative_ridership = 1.30 / 1.06
    relative_dwell = 1.07 / 1.01
    low_share = aggregate_boarding_gain(relative_ridership, relative_dwell, 0.30)
    high_share = aggregate_boarding_gain(relative_ridership, relative_dwell, 0.80)
    assert low_share == pytest.approx(0.0231, abs=0.0002)
    assert high_share == pytest.approx(0.1240, abs=0.0002)
    assert high_share > low_share


def test_benchmark_gain_threshold_is_half_log_ridership_ratio() -> None:
    ratio = 1.25
    threshold = approximate_gain_threshold(ratio)
    assert threshold == pytest.approx(math.log(ratio) / 2)


def test_exact_benchmark_passes_at_zero_fiscal_cost() -> None:
    # For r > 1, r > 1 + log(r), so this benchmark passes by convexity.
    result = exact_exponential_screen(
        ridership_ratio=1.25,
        pstar_to_actual_fare=1.0,
        fiscal_shadow_cost=0.0,
        time_cost_change_share=0.0,
    )
    assert result["q_free_over_q_optimal_paid"] == pytest.approx(1.25)
    assert result["required_q_ratio"] == pytest.approx(1 + math.log(1.25))
    assert result["free_fare_preferred"] is True


def test_fiscal_cost_can_reverse_exact_screen() -> None:
    low = exact_exponential_screen(1.20, 1.0, 0.0, 0.0)
    high = exact_exponential_screen(1.20, 1.0, 0.25, 0.0)
    assert low["free_fare_preferred"] is True
    assert high["free_fare_preferred"] is False


def test_required_gain_and_max_lambda_are_inverse_frontiers() -> None:
    required = required_boarding_gain(
        1.25, pstar_to_actual_fare=1.0, fiscal_shadow_cost=0.15
    )
    recovered = maximum_fiscal_shadow_cost(
        required["mechanism_required_gain"], 1.25
    )
    assert recovered == pytest.approx(0.15)
    assert required["crowding_required_gain_increment"] == 0


def test_crowding_penalty_is_separate_and_can_reverse_screen() -> None:
    no_penalty = exact_exponential_screen(1.20, 1.0, 0.0, 0.0, 0.0)
    crowded = exact_exponential_screen(1.20, 1.0, 0.0, 0.0, 0.10)
    assert no_penalty["free_fare_preferred"] is True
    assert crowded["required_q_ratio"] == pytest.approx(
        no_penalty["required_q_ratio"] + 0.10
    )
    assert crowded["free_fare_preferred"] is False


def test_dwell_share_threshold_matches_brief_formula_and_edges() -> None:
    rho_n = 1.30 / 1.06
    rho_d = 1.07 / 1.01
    result = dwell_share_threshold(rho_n, rho_d, required_gain=0.10)
    expected = (rho_d - 1) / (rho_n * (1 - 0.10) - 1)
    assert result["minimum_passenger_dwell_share"] == pytest.approx(expected)
    assert result["status"] == "within_feasible_share"

    zero_denominator_gain = 1 - 1 / rho_n
    zero = dwell_share_threshold(rho_n, rho_d, zero_denominator_gain)
    assert zero["minimum_passenger_dwell_share"] is None
    assert zero["status"] == "undefined_nonpositive_denominator"

    negative = dwell_share_threshold(rho_n, rho_d, zero_denominator_gain + 0.01)
    assert negative["minimum_passenger_dwell_share"] is None
    assert negative["status"] == "undefined_nonpositive_denominator"


def test_interval_and_scenario_classifications() -> None:
    assert classify_interval(0.15, 0.20, 0.05, 0.10) == "robustly_fare_free"
    assert (
        classify_interval(0.01, 0.04, 0.05, 0.10)
        == "robustly_positive_fare"
    )
    assert classify_interval(0.02, 0.12, 0.07, 0.15) == "indeterminate"
    assert classify_scenarios([True, True]) == "robustly_fare_free"
    assert classify_scenarios([False, False]) == "robustly_positive_fare"
    assert classify_scenarios([True, False]) == "indeterminate"


def test_current_route_grid_is_explicitly_partially_identified() -> None:
    grid, thresholds, aggregate = build_sensitivity_grid()
    assert len(grid) == 5 * 5 * 3 * 3 * 5 * 5 * 5 * 4
    assert len(thresholds) == 5
    assert len(aggregate) == 5
    assert thresholds["benchmark_required_boarding_gain"].between(0.06, 0.13).all()
    assert "overall_classification" not in thresholds
    assert {
        "implied_boarding_gain",
        "mechanism_required_gain",
        "crowding_required_gain_increment",
        "mechanism_fiscal_margin_before_crowding",
        "total_margin_after_crowding",
    }.issubset(grid.columns)
    assert set(grid["crowding_penalty_ratio"]) == set(CROWDING_PENALTY_RATIO)
    no_crowding = grid["crowding_penalty_ratio"].eq(0)
    assert (
        grid.loc[no_crowding, "mechanism_fiscal_margin_before_crowding"]
        == grid.loc[no_crowding, "total_margin_after_crowding"]
    ).all()


def test_part2_decision_materially_changes_output_path() -> None:
    bounds = select_output_path({
        "decision": "prefer_bounds_over_point_estimate",
        "part3_action": "use_bounds_and_break_even_frontiers",
    })
    point = select_output_path({
        "decision": "report_proxy_point_estimate",
        "part3_action": "use_point_mechanism_estimate",
        "part3_point_boarding_gain": 0.08,
        "part3_point_boarding_gain_low": 0.05,
        "part3_point_boarding_gain_high": 0.11,
    })
    assert bounds["output_path"] == "bounds_and_break_even_frontiers"
    assert bounds["point_classification_suppressed"] is True
    assert point["output_path"] == "estimate_based_comparison"
    assert point["point_classification_suppressed"] is False
    _, thresholds, _ = build_sensitivity_grid()
    bounds_comparison = build_estimate_comparison(thresholds, bounds)
    point_comparison = build_estimate_comparison(thresholds, point)
    assert set(bounds_comparison["estimate_based_comparison"]) == {
        "suppressed_by_part2_decision"
    }
    assert "suppressed_by_part2_decision" not in set(
        point_comparison["estimate_based_comparison"]
    )


def test_actual_part2_action_decision_pairs_change_path_without_invented_labels() -> None:
    bounds = select_output_path({
        "decision": "prefer_bounds_over_point_estimate",
        "part3_action": "use_bounds_and_break_even_frontiers",
    })
    point_without_structural_gain = select_output_path({
        "decision": "report_proxy_point_estimate",
        "part3_action": "use_point_mechanism_estimate",
    })
    assert bounds["output_path"] == "bounds_and_break_even_frontiers"
    assert (
        point_without_structural_gain["output_path"]
        == "estimate_based_comparison_unavailable"
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        select_output_path({
            "decision": "prefer_bounds_over_point_estimate",
            "part3_action": "use_point_mechanism_estimate",
        })


def test_machine_readable_outputs_keep_mechanisms_separate() -> None:
    frontiers, fiscal, crowding = build_frontiers()
    assert len(frontiers) == 5 * 5 * 5 * 5
    assert len(fiscal) == 5 * 5 * 5 * 9
    assert len(crowding) == 5 * 5 * 5 * 5 * 4
    assert {
        "mechanism_required_gain",
        "crowding_required_gain_increment",
        "total_required_gain",
    }.issubset(crowding.columns)
    infeasible = fiscal[~fiscal["fiscal_tolerance_feasible"]]
    assert infeasible["maximum_fiscal_shadow_cost"].isna().all()
    assert not infeasible.empty


def test_costs_do_not_treat_farebox_as_resource_cost() -> None:
    costs = build_cost_effectiveness()
    assert (costs["farebox_treatment"]
            == "fiscal transfer; excluded from real-resource cost").all()
    zero = costs[costs["nonfarebox_real_resource_share"].eq(0)]
    assert zero["real_resource_cost_sensitivity"].eq(0).all()
    assert costs[
        "reported_cost_per_system_adjusted_incremental_boarding"
    ].gt(0).all()
    assert set(costs["boarding_denominator_convention"]) == {
        name for name, _ in BOARDING_DENOMINATOR_CONVENTIONS
    }
    assert costs["metric_scope"].str.contains(
        "per boarding, not cost per unique rider"
    ).all()


def test_value_of_information_is_labeled_sensitivity() -> None:
    voi = build_value_of_information()
    assert len(voi) == 5 * 7
    assert voi["sensitivity_importance_rank"].between(1, 7).all()
    assert voi["interpretation"].str.contains(
        "not statistical uncertainty", case=False
    ).all()


def test_generated_report_and_outputs_are_consistent() -> None:
    gates = json.loads(
        (PROCESSED_DIR / "part2_validation_gates.json").read_text(
            encoding="utf-8"
        )
    )
    assumptions = json.loads(
        (PROCESSED_DIR / "part3_assumptions.json").read_text(encoding="utf-8")
    )
    thresholds = pd.read_csv(PROCESSED_DIR / "part3_route_thresholds.csv")
    integrated = pd.read_csv(PROCESSED_DIR / "part3_integrated_sensitivity.csv")
    report = (REPORT_DIR / "PART3_RESULTS.md").read_text(encoding="utf-8")

    assert assumptions["action"] == gates["part3_action"]
    assert assumptions["decision"] == gates["decision"]
    assert assumptions["output_path"] == "bounds_and_break_even_frontiers"
    b60 = thresholds.loc[thresholds["route"].eq("B60")].iloc[0]
    assert b60["benchmark_required_boarding_gain"] == pytest.approx(
        math.log(1.2675629289547121) / 2
    )
    assert b60["benchmark_minimum_passenger_dwell_share"] == pytest.approx(
        0.7331715670036121
    )
    assert "| B60 | 1.268 | 11.9% | 73.3% | infeasible |" in report
    assert set(integrated["crowding_penalty_ratio"]) == set(
        CROWDING_PENALTY_RATIO
    )
    assert "primary_frontier_margin" not in integrated.columns
    assert not (PROCESSED_DIR / "part3_sensitivity_grid.csv").exists()
