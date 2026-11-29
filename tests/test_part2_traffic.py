from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.estimate_part2_intensity import prepare_panel
from analysis.estimate_part2_traffic import add_donor_predicted_time


def test_predicted_running_time_excludes_own_route_and_pilot_routes() -> None:
    rows = []
    for route, treated, mpm, distance in (
        ("B1", False, 10.0, 1.0),
        ("B2", False, 20.0, 2.0),
        ("B60", True, 99.0, 1.5),
    ):
        rows.append(
            {
                "month": "2024-01-01",
                "weekday": "Monday",
                "hour": 8,
                "route_unit": route,
                "segment_id": f"{route}|S",
                "treated_route": treated,
                "primary_sample": True,
                "weekday_peak": True,
                "road_distance": distance,
                "minutes_per_mile": mpm,
                "average_travel_time": mpm * distance,
                "bus_trip_count": 100.0,
                "segment_boardings": 100.0,
                "boardings_per_trip": 1.0,
            }
        )
    predicted = add_donor_predicted_time(
        prepare_panel(pd.DataFrame(rows)), minimum_trips=1
    )
    by_route = predicted.set_index("route_unit")
    assert np.isclose(by_route.loc["B60", "donor_minutes_per_mile"], 15.0)
    assert np.isclose(by_route.loc["B60", "predicted_running_time"], 22.5)
    assert np.isclose(by_route.loc["B1", "donor_minutes_per_mile"], 20.0)
    assert np.isclose(by_route.loc["B2", "donor_minutes_per_mile"], 10.0)
    assert by_route.loc["B60", "traffic_index_level"] == "borough_month_weekday_hour"
