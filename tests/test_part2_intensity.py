from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.config import TREATED_UNITS
from analysis.estimate_part2_intensity import (
    assign_intensity_bins,
    calculate_contrast,
    compute_fixed_intensity,
    construct_model_frame,
    fit_fe_model,
    placebo_inference,
    prepare_panel,
)


def test_fixed_intensity_is_ratio_of_sums_and_requires_coverage() -> None:
    rows = []
    for month in pd.date_range("2024-09-01", "2024-12-01", freq="MS"):
        for cell in range(10):
            rows.append(
                {
                    "month": month,
                    "route_unit": "B60",
                    "segment_id": "S1",
                    "weekday": "Monday",
                    "hour": 8,
                    "segment_boardings": 20.0 if cell == 0 else 10.0,
                    "bus_trip_count": 10.0 if cell == 0 else 5.0,
                    "boardings_per_trip": 2.0,
                    "primary_sample": True,
                    "weekday_peak": True,
                }
            )
    panel = prepare_panel(pd.DataFrame(rows))
    intensity = compute_fixed_intensity(panel)
    expected = panel["segment_boardings"].sum() / panel["bus_trip_count"].sum()
    assert np.isclose(intensity.iloc[0]["fixed_intensity_bpt"], expected)
    assert bool(intensity.iloc[0]["adequate_paid_coverage"])
    assert intensity.iloc[0]["paid_months"] == 4
    assert intensity.iloc[0]["paid_compatible_cells"] == 40


def test_intensity_bins_are_non_overlapping() -> None:
    frame = pd.DataFrame(
        {
            "route_unit": np.repeat(["A", "B"], 8),
            "segment_id": [f"S{i}" for i in range(16)],
            "fixed_intensity_bpt": np.arange(1.0, 17.0),
            "adequate_paid_coverage": True,
        }
    )
    binned, summary = assign_intensity_bins(frame)
    assert binned["pooled_quartile"].between(1, 4).all()
    assert binned["within_route_quartile"].between(1, 4).all()
    assert not binned["segment_id"].duplicated().any()
    pooled = summary.loc[summary["binning"].eq("pooled_absolute")]
    assert pooled["segments"].sum() == len(frame)
    for left, right in zip(
        pooled.sort_values("quartile")["maximum_observed_bpt"][:-1],
        pooled.sort_values("quartile")["minimum_observed_bpt"][1:],
    ):
        assert left < right


def test_fe_model_uses_cell_and_month_fixed_effects() -> None:
    rows = []
    for month_index, month in enumerate(
        pd.date_range("2024-01-01", "2024-04-01", freq="MS")
    ):
        for cell_index, cell in enumerate(("S1|Monday|8", "S2|Tuesday|17")):
            free = float(month_index < 2)
            interaction = free * (cell_index + 1)
            rows.append(
                {
                    "average_travel_time": 10 + cell_index + month_index - interaction,
                    "bus_trip_count": 10,
                    "route_unit": "R1" if cell_index == 0 else "R2",
                    "cell_fe": cell,
                    "month": month,
                    "free": free,
                    "interaction": interaction,
                }
            )
    panel = pd.DataFrame(rows)
    data = construct_model_frame(
        panel, ["free", "interaction"], mask=pd.Series(True, index=panel.index)
    )
    fit = fit_fe_model(data, ["free", "interaction"])
    assert fit.absorption["converged"]
    assert fit.absorption["max_abs_group_mean"] <= 1e-10
    assert list(fit.beta.index) == ["free", "interaction"]
    assert fit.n == len(panel)


def test_q4_minus_q1_contrast_uses_covariance() -> None:
    estimates = pd.Series({"q1": 1.0, "q2": 2.0, "q3": 3.0, "q4": -1.0})
    covariance = pd.DataFrame(
        np.diag([0.04, 0.09, 0.16, 0.25]),
        index=estimates.index,
        columns=estimates.index,
    )
    estimate, se = calculate_contrast(
        estimates, covariance, pd.Series({"q4": 1.0, "q1": -1.0})
    )
    assert estimate == -2.0
    assert np.isclose(se, np.sqrt(0.29))


def test_placebo_inference_is_reproducible() -> None:
    treated = sorted(TREATED_UNITS)
    donors = [f"D{i}" for i in range(len(treated))]
    route_stats = pd.DataFrame(
        {
            "route_unit": treated + donors,
            "high_minus_low_change_minutes": [-1.0] * len(treated)
            + np.linspace(-0.5, 0.5, len(donors)).tolist(),
        }
    )
    donor_pool = pd.DataFrame(
        {
            "treated_route": treated,
            "donor_route": donors,
            "selected_final": True,
        }
    )
    first, first_draws = placebo_inference(
        route_stats, donor_pool, draws=100, seed=123
    )
    second, second_draws = placebo_inference(
        route_stats, donor_pool, draws=100, seed=123
    )
    assert first == second
    pd.testing.assert_frame_equal(first_draws, second_draws)
