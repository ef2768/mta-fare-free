from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.config import PROCESSED_DIR, REPORT_DIR
from analysis.build_part2_panel import (
    attach_apc_to_segments,
    build_apc_stop_segment_map,
    build_mechanism_panel,
    build_stop_segment_map,
    collapse_segment_variants,
    infer_direction_crosswalk,
    normalize_apc,
    normalize_schedule,
    normalize_segments,
)
from analysis.estimate_part2 import (
    RegressionResult,
    _change_model_beta,
    _change_sufficient_statistics,
    absorb_fixed_effects,
    build_balanced_change_panel,
    exposure_diagnostics,
    fit_mechanism,
    validation_gates,
)


def _schedule_rows() -> list[dict]:
    return [
        {
            "route_id": "B60",
            "direction": "N",
            "stop_id": "A",
            "stop_sequence": "1",
            "timepoint": "1",
            "trip_rows": "10",
        },
        {
            "route_id": "B60",
            "direction": "N",
            "stop_id": "B",
            "stop_sequence": "2",
            "timepoint": "0",
            "trip_rows": "10",
        },
        {
            "route_id": "B60",
            "direction": "N",
            "stop_id": "C",
            "stop_sequence": "3",
            "timepoint": "1",
            "trip_rows": "10",
        },
    ]


def test_stop_to_segment_assigns_origin_and_intermediate_only() -> None:
    schedule = normalize_schedule(_schedule_rows())
    mapping, diagnostics = build_stop_segment_map(schedule)
    assert diagnostics["routes_with_segments"] == 1
    assert set(mapping["stop_id"]) == {"A", "B"}
    assert mapping["segment_id"].nunique() == 1


def test_apc_sequence_mapper_and_direction_overlap() -> None:
    segments = normalize_segments(
        [
            {
                "year": "2024",
                "month": "1",
                "day_of_week": "Monday",
                "hour_of_day": "8",
                "route_id": "B60",
                "direction": "N",
                "route_type": "Local",
                "stop_order": "1",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "C",
                "road_distance": "1",
                "average_travel_time": "10",
                "average_road_speed": "6",
                "bus_trip_count": "20",
            }
        ]
    )
    apc = normalize_apc(
        [
            {
                "month": "2024-01-01T00:00:00.000",
                "weekday": "Monday",
                "hour": "08",
                "route_id": "B60",
                "direction_id": "0",
                "stop_id": "A",
                "stop_sequence": "1",
                "estimated_boardings": "10",
                "source_row_count": "1",
            },
            {
                "month": "2024-01-01T00:00:00.000",
                "weekday": "Monday",
                "hour": "08",
                "route_id": "B60",
                "direction_id": "0",
                "stop_id": "B",
                "stop_sequence": "2",
                "estimated_boardings": "5",
                "source_row_count": "1",
            },
            {
                "month": "2024-01-01T00:00:00.000",
                "weekday": "Monday",
                "hour": "08",
                "route_id": "B60",
                "direction_id": "0",
                "stop_id": "C",
                "stop_sequence": "3",
                "estimated_boardings": "1",
                "source_row_count": "1",
            },
        ]
    )
    crosswalk = infer_direction_crosswalk(apc, segments)
    assert crosswalk.iloc[0]["direction"] == "N"
    stop_map, diagnostics = build_apc_stop_segment_map(apc, segments, crosswalk)
    assert diagnostics["segments_with_sequence"] == 1
    assert set(stop_map["stop_id"]) == {"A", "B"}
    boardings, join_diag = attach_apc_to_segments(apc, stop_map, crosswalk)
    assert join_diag["apc_rows_with_segment"] == 2
    assert join_diag["mapped_boardings"] == 15
    assert join_diag["total_boardings"] == 16
    assert join_diag["apc_boarding_share_mapped"] == 15 / 16
    assert boardings.iloc[0]["segment_boardings"] == 15


def test_collapse_segment_variants_trip_weights() -> None:
    segments = normalize_segments(
        [
            {
                "year": "2024",
                "month": "1",
                "day_of_week": "Monday",
                "hour_of_day": "8",
                "route_id": "M116",
                "direction": "W",
                "route_type": "Local",
                "stop_order": "1",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "B",
                "road_distance": "1",
                "average_travel_time": "10",
                "average_road_speed": "6",
                "bus_trip_count": "10",
            },
            {
                "year": "2024",
                "month": "1",
                "day_of_week": "Monday",
                "hour_of_day": "8",
                "route_id": "M116",
                "direction": "W",
                "route_type": "Local",
                "stop_order": "1",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "B",
                "road_distance": "2",
                "average_travel_time": "20",
                "average_road_speed": "6",
                "bus_trip_count": "30",
            },
        ]
    )
    assert len(segments) == 1
    assert segments.iloc[0]["bus_trip_count"] == 40
    assert segments.iloc[0]["average_travel_time"] == 17.5
    assert segments.iloc[0]["route_type"] == "Local"


def test_mechanism_panel_flags_free_fare_on_treated_pilot_months() -> None:
    segments = normalize_segments(
        [
            {
                "year": "2024",
                "month": "1",
                "day_of_week": "Monday",
                "hour_of_day": "8",
                "route_id": "B60",
                "direction": "N",
                "route_type": "Local",
                "stop_order": "1",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "C",
                "road_distance": "1",
                "average_travel_time": "10",
                "average_road_speed": "6",
                "bus_trip_count": "20",
            },
            {
                "year": "2024",
                "month": "9",
                "day_of_week": "Monday",
                "hour_of_day": "8",
                "route_id": "B60",
                "direction": "N",
                "route_type": "Local",
                "stop_order": "1",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "C",
                "road_distance": "1",
                "average_travel_time": "11",
                "average_road_speed": "5.5",
                "bus_trip_count": "20",
            },
        ]
    )
    boardings = pd.DataFrame(
        [
            {
                "month": pd.Timestamp("2024-01-01"),
                "weekday": "Monday",
                "hour": 8,
                "route_id": "B60",
                "route_unit": "B60",
                "direction": "N",
                "segment_id": "B60|N|A->C",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "C",
                "segment_boardings": 30.0,
                "stop_count": 2,
                "apc_source_rows": 2,
            },
            {
                "month": pd.Timestamp("2024-09-01"),
                "weekday": "Monday",
                "hour": 8,
                "route_id": "B60",
                "route_unit": "B60",
                "direction": "N",
                "segment_id": "B60|N|A->C",
                "timepoint_stop_id": "A",
                "next_timepoint_stop_id": "C",
                "segment_boardings": 20.0,
                "stop_count": 2,
                "apc_source_rows": 2,
            },
        ]
    )
    panel = build_mechanism_panel(segments, boardings)
    assert bool(panel.loc[panel["month"].eq("2024-01-01"), "free_fare"].iloc[0])
    assert not bool(panel.loc[panel["month"].eq("2024-09-01"), "free_fare"].iloc[0])
    assert panel.loc[panel["month"].eq("2024-01-01"), "boardings_per_trip"].iloc[0] == 1.5


def test_fit_mechanism_recovers_negative_interaction() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for month in pd.date_range("2024-01-01", "2024-12-01", freq="MS"):
        free = month <= pd.Timestamp("2024-08-01")
        for hour in (8, 17):
            for segment in ("S1", "S2", "S3"):
                boardings = float(rng.uniform(5, 40))
                travel = (
                    8.0
                    + 0.05 * boardings
                    - 0.03 * free * boardings
                    + rng.normal(0, 0.05)
                )
                rows.append(
                    {
                        "month": month,
                        "weekday": "Monday",
                        "hour": hour,
                        "route_unit": "B60",
                        "segment_id": segment,
                        "average_travel_time": travel,
                        "segment_boardings": boardings,
                        "boardings_per_trip": boardings,
                        "free_fare": free,
                        "free_x_boardings": float(free) * boardings,
                        "free_x_boardings_per_trip": float(free) * boardings,
                        "primary_sample": True,
                    }
                )
    for month in pd.date_range("2024-01-01", "2024-12-01", freq="MS"):
        for hour in (8, 17):
            boardings = float(rng.uniform(5, 40))
            travel = 7.5 + 0.05 * boardings + rng.normal(0, 0.05)
            rows.append(
                {
                    "month": month,
                    "weekday": "Monday",
                    "hour": hour,
                    "route_unit": "B14",
                    "segment_id": "D1",
                    "average_travel_time": travel,
                    "segment_boardings": boardings,
                    "boardings_per_trip": boardings,
                    "free_fare": False,
                    "free_x_boardings": 0.0,
                    "free_x_boardings_per_trip": 0.0,
                    "primary_sample": True,
                }
            )
    panel = pd.DataFrame(rows)
    result = fit_mechanism(panel, name="sim", sample_mask=panel["primary_sample"])
    assert result.beta_interaction < -0.01
    assert result.t_interaction < -1.64
    assert result.max_abs_fe_mean <= 1e-10


def test_alternating_projection_converges_for_non_nested_fixed_effects() -> None:
    frame = pd.DataFrame(
        {
            "segment_id": ["a", "a", "b", "b", "c", "c"],
            "month": [1, 2, 1, 3, 2, 3],
            "weekday": ["M", "T", "T", "M", "M", "T"],
            "hour": [8, 17, 8, 17, 17, 8],
            "y": [1.0, 4.0, 2.0, 8.0, 3.0, 9.0],
        }
    )
    residual, diagnostics = absorb_fixed_effects(
        frame, ["y"], ["segment_id", "month", "weekday", "hour"]
    )
    assert diagnostics["converged"]
    assert diagnostics["max_abs_group_mean"] <= 1e-10
    for group in ("segment_id", "month", "weekday", "hour"):
        assert residual.groupby(group)["y"].mean().abs().max() <= 1e-10


def test_exposure_diagnostics_count_minimum_trip_failures() -> None:
    panel = pd.DataFrame(
        {
            "primary_sample": [True, True, True],
            "boardings_per_trip": [1.0, 2.0, 100.0],
            "bus_trip_count": [2, 7, 12],
            "treated_route": [True, True, False],
            "route_unit": ["B60", "B60", "B1"],
            "month": pd.to_datetime(["2024-01-01"] * 3),
            "segment_id": ["a", "b", "c"],
        }
    )
    diagnostics = exposure_diagnostics(panel)
    assert diagnostics["minimum_trip_rules"]["5"]["cells_failing"] == 1
    assert diagnostics["minimum_trip_rules"]["10"]["cells_failing"] == 2


def test_generated_report_labels_downloaded_sample_peak_only() -> None:
    report = (REPORT_DIR / "PART2_RESULTS.md").read_text(encoding="utf-8")
    assert "weekday peak hours" in report
    assert "all_weekday_hours" not in report
    assert "Local/ Limited" not in report


def test_balanced_change_panel_requires_same_calendar_cell() -> None:
    rows = []
    for year in (2023, 2024):
        rows.append(
            {
                "average_travel_time": 10.0 + (year == 2024),
                "year_2024": year == 2024,
                "segment_time_cell": "B60|N|A->B|Monday|8",
                "month_of_year": 1,
                "bus_trip_count": 10,
                "route_unit": "B60",
            }
        )
    rows.append(
        {
            "average_travel_time": 12.0,
            "year_2024": True,
            "segment_time_cell": "B60|N|B->C|Monday|8",
            "month_of_year": 1,
            "bus_trip_count": 10,
            "route_unit": "B60",
        }
    )
    change, diagnostics = build_balanced_change_panel(pd.DataFrame(rows))
    assert len(change) == 1
    assert change.iloc[0]["delta_minutes"] == 1.0
    assert diagnostics["years_compared"] == [2023, 2024]
    assert "January-August 2023 is paid pre-pilot" in diagnostics["pilot_timing"]


def test_change_sufficient_statistic_matches_explicit_month_fe() -> None:
    change = pd.DataFrame(
        {
            "route_unit": ["B60", "B1", "B60", "B1"],
            "month_of_year": [1, 1, 2, 2],
            "delta_minutes": [2.0, 0.0, 4.0, 1.0],
            "pair_weight": [2.0, 3.0, 4.0, 5.0],
        }
    )
    work = change.assign(treated=[1.0, 0.0, 1.0, 0.0])
    residual, _ = absorb_fixed_effects(
        work,
        ["delta_minutes", "treated"],
        ["month_of_year"],
        weights=work["pair_weight"],
    )
    sqrt_w = np.sqrt(work["pair_weight"].to_numpy())
    expected = np.linalg.lstsq(
        residual[["treated"]].to_numpy() * sqrt_w[:, None],
        residual["delta_minutes"].to_numpy() * sqrt_w,
        rcond=None,
    )[0][0]
    actual = _change_model_beta(_change_sufficient_statistics(change), {"B60"})
    assert np.isclose(actual, expected)


def test_part3_action_vocabulary_success_and_bounds() -> None:
    primary = RegressionResult(
        "primary",
        100,
        0.0,
        0.0,
        -0.2,
        0.1,
        0.1,
        0.05,
        -4.0,
        max_abs_fe_mean=1e-12,
    )
    weak_placebo = RegressionResult(
        "placebo", 100, 0.0, 0.0, -0.01, 0.1, 0.1, 0.1, -0.1
    )
    names = [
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
    rows = pd.DataFrame(
        {
            "specification": names,
            "beta_free_x_boardings": [-0.2] * len(names),
            "max_abs_fe_mean": [1e-12] * len(names),
        }
    )
    checks = {
        "placebo_donor_fake_free": weak_placebo,
        "placebo_post_as_free": weak_placebo,
    }
    success = validation_gates(
        primary,
        checks,
        {"is_pooled_fe_estimand": True, "two_sided_randomization_p": 0.05},
        rows,
    )
    assert success["part3_action"] == "use_point_mechanism_estimate"
    bounds = validation_gates(
        primary,
        checks,
        {"is_pooled_fe_estimand": False, "diagnostic_two_sided_p": 0.05},
        rows,
    )
    assert bounds["part3_action"] == "use_bounds_and_break_even_frontiers"


def test_generated_part3_action_uses_downstream_vocabulary() -> None:
    gates = json.loads(
        (PROCESSED_DIR / "part2_validation_gates.json").read_text(encoding="utf-8")
    )
    assert gates["part3_action"] in {
        "use_point_mechanism_estimate",
        "use_bounds_and_break_even_frontiers",
    }
    assert gates["part3_action"] == "use_bounds_and_break_even_frontiers"
    assert gates["route_assignment_p_value"] is None
