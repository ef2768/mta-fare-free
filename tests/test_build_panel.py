from __future__ import annotations

import pandas as pd
import pytest

from analysis.build_panel import (
    add_design_fields,
    build_apc_bridge,
    build_service_panel,
    build_speed_panel,
    canonical_route,
    treatment_share,
)


def test_route_crosswalk_groups_pilot_branches() -> None:
    assert canonical_route("Bx18") == "BX18AB"
    assert canonical_route("BX18B") == "BX18AB"
    assert canonical_route("s46") == "S46_S96"
    assert canonical_route("S96") == "S46_S96"
    assert canonical_route("B60") == "B60"


def test_partial_treatment_month_and_boundaries() -> None:
    assert treatment_share(pd.Timestamp("2023-08-01")) == 0
    assert treatment_share(pd.Timestamp("2023-09-01")) == pytest.approx(7 / 30)
    assert treatment_share(pd.Timestamp("2023-10-01")) == 1
    assert treatment_share(pd.Timestamp("2024-08-01")) == 1
    assert treatment_share(pd.Timestamp("2024-09-01")) == 0


def test_speed_is_recomputed_after_combining_route_branches() -> None:
    rows = [
        {
            "month": "2023-10-01T00:00:00.000",
            "borough": "Bronx",
            "day_type": "1",
            "trip_type": "Local",
            "route_id": "BX18A",
            "period": "Peak",
            "total_operating_time": "10",
            "total_mileage": "50",
            "average_speed": "5",
        },
        {
            "month": "2023-10-01T00:00:00.000",
            "borough": "Bronx",
            "day_type": "1",
            "trip_type": "Local",
            "route_id": "BX18B",
            "period": "Peak",
            "total_operating_time": "20",
            "total_mileage": "140",
            "average_speed": "7",
        },
    ]
    panel = build_speed_panel(rows)
    assert len(panel) == 1
    assert panel.loc[0, "route_unit"] == "BX18AB"
    assert panel.loc[0, "source_route_ids"] == "BX18A;BX18B"
    assert panel.loc[0, "average_speed_mph"] == pytest.approx(190 / 30)


def test_service_ratio_uses_combined_counts() -> None:
    rows = [
        {
            "month": "2023-10-01T00:00:00.000",
            "borough": "Staten Island",
            "day_type": "1",
            "trip_type": "Local",
            "route_id": "S46",
            "period": "Peak",
            "actual_number_of_buses": "90",
            "scheduled_number_of_buses": "100",
            "service_delivered": "0.9",
        },
        {
            "month": "2023-10-01T00:00:00.000",
            "borough": "Staten Island",
            "day_type": "1",
            "trip_type": "Limited",
            "route_id": "S96",
            "period": "Peak",
            "actual_number_of_buses": "40",
            "scheduled_number_of_buses": "50",
            "service_delivered": "0.8",
        },
    ]
    panel = build_service_panel(rows)
    assert len(panel) == 1
    assert panel.loc[0, "service_delivered_ratio"] == pytest.approx(130 / 150)


def test_apc_measure_is_explicitly_not_total_q() -> None:
    rows = [
        {
            "month": "2024-01-01T00:00:00.000",
            "weekday": "Monday",
            "route_id": "B60",
            "apc_boarding_index": "100",
            "source_row_count": "10",
            "nonnull_ridership_rows": "10",
        },
        {
            "month": "2024-01-01T00:00:00.000",
            "weekday": "Tuesday",
            "route_id": "B60",
            "apc_boarding_index": "120",
            "source_row_count": "12",
            "nonnull_ridership_rows": "12",
        },
    ]
    bridge = build_apc_bridge(rows)
    assert len(bridge) == 1
    assert bridge.loc[0, "day_type"] == 1
    assert bridge.loc[0, "apc_boarding_index"] == 220
    assert not bool(bridge.loc[0, "measure_is_total_q"])


def test_bx18_redesign_month_is_excluded_from_primary_sample() -> None:
    panel = pd.DataFrame(
        [
            {
                "month": pd.Timestamp("2023-01-01"),
                "route_unit": "BX18AB",
                "day_type": 1,
                "period": "Peak",
                "average_speed_mph": 6.0,
            },
            {
                "month": pd.Timestamp("2023-02-01"),
                "route_unit": "BX18AB",
                "day_type": 1,
                "period": "Peak",
                "average_speed_mph": 6.0,
            },
        ]
    )
    designed = add_design_fields(panel)
    assert bool(designed.loc[0, "analysis_excluded"])
    assert not bool(designed.loc[0, "primary_sample"])
    assert not bool(designed.loc[1, "analysis_excluded"])
    assert bool(designed.loc[1, "primary_sample"])
