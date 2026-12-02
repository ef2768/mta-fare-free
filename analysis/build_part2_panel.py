"""Build the Part 2 stop-to-segment boarding / travel-time panel."""

from __future__ import annotations

import argparse
import json
from datetime import date
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analysis.build_panel import canonical_route, period_label, treatment_share
from analysis.config import (
    DATASETS,
    PILOT_END,
    PROCESSED_DIR,
    RAW_DIR,
    REPORT_DIR,
    TREATED_UNITS,
    ensure_directories,
)
from analysis.socrata import CachedSocrataClient

WEEKDAY_PEAK_HOURS = frozenset({7, 8, 9, 16, 17, 18})
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
SOURCE_ROUTE_IDS = {
    "B60": ("B60",),
    "BX18AB": ("BX18A", "BX18B", "BX18"),
    "M116": ("M116",),
    "Q4": ("Q4",),
    "S46_S96": ("S46", "S96"),
}
PEAK_HOUR_SQL = "hour in('07','08','09','16','17','18')"
PEAK_WEEKDAY_SQL = (
    "weekday in('Monday','Tuesday','Wednesday','Thursday','Friday')"
)
SEG_PEAK_SQL = (
    "day_of_week in('Monday','Tuesday','Wednesday','Thursday','Friday') "
    "and hour_of_day in(7,8,9,16,17,18)"
)


def analysis_route_ids(donor_pool: pd.DataFrame) -> list[str]:
    """Treated source IDs plus Part 1 selected donors (depends on final_donor_pool)."""
    selected = donor_pool.loc[donor_pool["selected_final"].astype(bool), "donor_route"]
    donor_ids = {str(route).upper() for route in selected}
    treated_ids = {route for routes in SOURCE_ROUTE_IDS.values() for route in routes}
    return sorted(donor_ids | treated_ids)


def _chunked(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _in_clause(route_ids: list[str]) -> str:
    return ",".join(f"'{route}'" for route in route_ids)


def fetch_route_segments(
    client: CachedSocrataClient, route_id: str, *, refresh: bool
) -> list[dict[str, Any]]:
    # Primary mechanism panel: 2024 weekday-peak Local/Limited segments only.
    # Include Local and Limited; School trips remain excluded.
    return client.query(
        DATASETS["segment_speed"]["id"],
        params={
            "$select": (
                "year,month,day_of_week,hour_of_day,route_id,direction,"
                "route_type,stop_order,timepoint_stop_id,next_timepoint_stop_id,"
                "road_distance,average_travel_time,average_road_speed,bus_trip_count"
            ),
            "$where": (
                f"year=2024 and route_id='{route_id}' "
                "and route_type in('Local','Limited') "
                f"and {SEG_PEAK_SQL}"
            ),
            "$order": "direction,month,day_of_week,hour_of_day,stop_order",
        },
        cache_name=f"part2_segment_peak_v2_{route_id}",
        refresh=refresh,
    )


def fetch_route_reduced_form_segments(
    client: CachedSocrataClient, route_id: str, *, refresh: bool
) -> list[dict[str, Any]]:
    """Fetch same-calendar Jan-Aug 2023/2024 peak segment outcomes."""
    return client.query(
        DATASETS["segment_speed"]["id"],
        params={
            "$select": (
                "year,month,day_of_week,hour_of_day,route_id,direction,"
                "route_type,stop_order,timepoint_stop_id,next_timepoint_stop_id,"
                "road_distance,average_travel_time,average_road_speed,bus_trip_count"
            ),
            "$where": (
                f"year in(2023,2024) and month between 1 and 8 "
                f"and route_id='{route_id}' "
                "and route_type in('Local','Limited') "
                f"and {SEG_PEAK_SQL}"
            ),
            "$order": "year,month,direction,day_of_week,hour_of_day,stop_order",
        },
        cache_name=f"part2_reduced_form_peak_2023_2024_{route_id}",
        refresh=refresh,
    )


def fetch_route_apc(
    client: CachedSocrataClient, route_id: str, *, refresh: bool
) -> list[dict[str, Any]]:
    # APC starts Jan 2024 — no pre-pilot boarding window for Part 2.
    return client.query(
        DATASETS["apc_stop_ridership"]["id"],
        params={
            "$select": (
                "month,weekday,hour,route_id,direction_id,stop_id,stop_sequence,"
                "sum(estimated_ridership) as estimated_boardings,"
                "count(*) as source_row_count"
            ),
            "$where": (
                "month between '2024-01-01T00:00:00' and '2024-12-31T23:59:59' "
                f"and route_id='{route_id}' "
                "and lower(trip_type) in('local','limited') "
                f"and {PEAK_WEEKDAY_SQL} and {PEAK_HOUR_SQL}"
            ),
            "$group": (
                "month,weekday,hour,route_id,direction_id,stop_id,stop_sequence"
            ),
            "$order": "month,weekday,hour,direction_id,stop_sequence",
        },
        cache_name=f"part2_apc_peak_v2_{route_id}",
        refresh=refresh,
    )


def normalize_segments(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    frame["direction"] = frame["direction"].astype(str).str.upper()
    frame["month"] = pd.to_datetime(
        dict(year=frame["year"].astype(int), month=frame["month"].astype(int), day=1)
    )
    frame["weekday"] = frame["day_of_week"].astype(str)
    frame["hour"] = pd.to_numeric(frame["hour_of_day"], errors="coerce").astype("Int64")
    frame["timepoint_stop_id"] = frame["timepoint_stop_id"].astype(str)
    frame["next_timepoint_stop_id"] = frame["next_timepoint_stop_id"].astype(str)
    for column in (
        "road_distance",
        "average_travel_time",
        "average_road_speed",
        "bus_trip_count",
        "stop_order",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["segment_id"] = (
        frame["route_id"]
        + "|"
        + frame["direction"]
        + "|"
        + frame["timepoint_stop_id"]
        + "->"
        + frame["next_timepoint_stop_id"]
    )
    frame["weekday_peak"] = frame["weekday"].isin(WEEKDAYS) & frame["hour"].isin(
        WEEKDAY_PEAK_HOURS
    )
    return collapse_segment_variants(frame)


def collapse_segment_variants(frame: pd.DataFrame) -> pd.DataFrame:
    """Trip-weight duplicate shape/variant rows for the same timepoint pair."""
    if frame.empty:
        return frame
    work = frame.copy()
    work["tt_num"] = work["average_travel_time"] * work["bus_trip_count"]
    work["dist_num"] = work["road_distance"] * work["bus_trip_count"]
    keys = [
        "month",
        "weekday",
        "hour",
        "route_id",
        "route_unit",
        "direction",
        "segment_id",
        "timepoint_stop_id",
        "next_timepoint_stop_id",
        "weekday_peak",
    ]
    grouped = (
        work.groupby(keys, dropna=False)
        .agg(
            bus_trip_count=("bus_trip_count", "sum"),
            tt_num=("tt_num", "sum"),
            dist_num=("dist_num", "sum"),
            stop_order=("stop_order", "min"),
            source_variant_rows=("route_id", "size"),
            route_type=(
                "route_type",
                lambda values: (
                    next(iter(set(values.dropna().astype(str))))
                    if len(set(values.dropna().astype(str))) == 1
                    else "Pooled Local/Limited"
                ),
            ),
        )
        .reset_index()
    )
    grouped["average_travel_time"] = np.where(
        grouped["bus_trip_count"] > 0,
        grouped["tt_num"] / grouped["bus_trip_count"],
        np.nan,
    )
    grouped["road_distance"] = np.where(
        grouped["bus_trip_count"] > 0,
        grouped["dist_num"] / grouped["bus_trip_count"],
        np.nan,
    )
    grouped["average_road_speed"] = np.where(
        grouped["average_travel_time"] > 0,
        60.0 * grouped["road_distance"] / grouped["average_travel_time"],
        np.nan,
    )
    grouped["minutes_per_mile"] = np.where(
        grouped["road_distance"] > 0,
        grouped["average_travel_time"] / grouped["road_distance"],
        np.nan,
    )
    return grouped.drop(columns=["tt_num", "dist_num"])


def normalize_apc(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    frame["month"] = pd.to_datetime(frame["month"]).dt.to_period("M").dt.to_timestamp()
    frame["weekday"] = frame["weekday"].astype(str)
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce").astype("Int64")
    frame["direction_id"] = frame["direction_id"].astype(str)
    frame["stop_id"] = frame["stop_id"].astype(str)
    frame["stop_sequence"] = pd.to_numeric(frame["stop_sequence"], errors="coerce")
    frame["estimated_boardings"] = pd.to_numeric(
        frame["estimated_boardings"], errors="coerce"
    )
    frame["source_row_count"] = pd.to_numeric(frame["source_row_count"], errors="coerce")
    return frame


def normalize_schedule(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Kept for tests and optional diagnostics; Part 2 mapping uses APC sequences."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    frame["direction"] = frame["direction"].astype(str).str.upper()
    frame["stop_id"] = frame["stop_id"].astype(str)
    frame["stop_sequence"] = pd.to_numeric(frame["stop_sequence"], errors="coerce")
    frame["timepoint"] = (
        pd.to_numeric(frame["timepoint"], errors="coerce").fillna(0).astype(int)
    )
    frame["trip_rows"] = pd.to_numeric(frame.get("trip_rows", 1), errors="coerce")
    return (
        frame.sort_values(
            ["route_id", "direction", "stop_id", "trip_rows"], ascending=False
        )
        .drop_duplicates(["route_id", "direction", "stop_id"], keep="first")
        .copy()
    )


def build_stop_segment_map(schedule: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Schedule-based mapper retained for unit tests."""
    records: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "routes_with_segments": 0,
        "stop_assignments": 0,
        "unmapped_stops": 0,
        "routes_missing_timepoints": [],
    }
    for (route_id, direction), group in schedule.groupby(["route_id", "direction"]):
        ordered = group.sort_values("stop_sequence")
        timepoints = ordered.loc[ordered["timepoint"].eq(1)].copy()
        if len(timepoints) < 2:
            diagnostics["routes_missing_timepoints"].append(f"{route_id}|{direction}")
            continue
        diagnostics["routes_with_segments"] += 1
        tp_rows = timepoints.to_dict("records")
        for idx, origin in enumerate(tp_rows[:-1]):
            destination = tp_rows[idx + 1]
            members = ordered[
                ordered["stop_sequence"].between(
                    origin["stop_sequence"],
                    destination["stop_sequence"],
                    inclusive="left",
                )
            ]
            for _, stop in members.iterrows():
                records.append(
                    {
                        "route_id": route_id,
                        "direction": direction,
                        "stop_id": stop["stop_id"],
                        "stop_sequence": stop["stop_sequence"],
                        "is_timepoint": int(stop["timepoint"] == 1),
                        "timepoint_stop_id": str(origin["stop_id"]),
                        "next_timepoint_stop_id": str(destination["stop_id"]),
                        "segment_id": (
                            f"{route_id}|{direction}|{origin['stop_id']}->"
                            f"{destination['stop_id']}"
                        ),
                    }
                )
                diagnostics["stop_assignments"] += 1
    mapping = pd.DataFrame(records)
    if mapping.empty:
        diagnostics["unmapped_stops"] = int(len(schedule))
        return mapping, diagnostics
    assigned = set(zip(mapping["route_id"], mapping["direction"], mapping["stop_id"]))
    schedule_keys = set(
        zip(schedule["route_id"], schedule["direction"], schedule["stop_id"])
    )
    diagnostics["unmapped_stops"] = len(schedule_keys - assigned)
    return mapping, diagnostics


def infer_direction_crosswalk(
    apc: pd.DataFrame, segments: pd.DataFrame
) -> pd.DataFrame:
    """Match APC direction_id to compass direction by shared stop IDs."""
    if apc.empty or segments.empty:
        return pd.DataFrame(columns=["route_id", "direction_id", "direction", "matches"])

    apc_stops = (
        apc.groupby(["route_id", "direction_id"])["stop_id"]
        .apply(lambda values: set(values.astype(str)))
        .to_dict()
    )
    seg_stop_map: dict[tuple[str, str], set[str]] = {}
    for (route_id, direction), group in segments.groupby(["route_id", "direction"]):
        seg_stop_map[(route_id, direction)] = set(group["timepoint_stop_id"].astype(str)) | set(
            group["next_timepoint_stop_id"].astype(str)
        )

    rows: list[dict[str, Any]] = []
    for (route_id, direction_id), stops in apc_stops.items():
        best_direction = None
        best_overlap = -1
        for (seg_route, direction), seg_set in seg_stop_map.items():
            if seg_route != route_id:
                continue
            overlap = len(stops & seg_set)
            if overlap > best_overlap:
                best_overlap = overlap
                best_direction = direction
        if best_direction is not None and best_overlap > 0:
            rows.append(
                {
                    "route_id": route_id,
                    "direction_id": str(direction_id),
                    "direction": best_direction,
                    "matches": best_overlap,
                }
            )
    return pd.DataFrame(rows)


def build_apc_stop_segment_map(
    apc: pd.DataFrame, segments: pd.DataFrame, direction_crosswalk: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign each APC stop to at most one segment via non-overlapping intervals."""
    diagnostics: dict[str, Any] = {
        "stop_assignments": 0,
        "segments_with_sequence": 0,
        "segments_missing_sequence": 0,
        "duplicate_stop_assignments_prevented": 0,
    }
    if apc.empty or segments.empty or direction_crosswalk.empty:
        return pd.DataFrame(), diagnostics

    seq = apc.groupby(["route_id", "direction_id", "stop_id"], as_index=False)[
        "stop_sequence"
    ].median()
    seq = seq.merge(
        direction_crosswalk[["route_id", "direction_id", "direction"]],
        on=["route_id", "direction_id"],
        how="inner",
    )
    seq_lookup = {
        (row.route_id, row.direction, row.stop_id): float(row.stop_sequence)
        for row in seq.itertuples(index=False)
    }
    stop_rows = seq[
        ["route_id", "direction_id", "direction", "stop_id", "stop_sequence"]
    ].drop_duplicates()

    segment_defs = segments[
        [
            "route_id",
            "direction",
            "segment_id",
            "timepoint_stop_id",
            "next_timepoint_stop_id",
        ]
    ].drop_duplicates()

    # Score candidate intervals, then greedily keep a non-overlapping partition
    # ordered by APC sequence so Local/Limited variants do not double-count stops.
    candidates: list[dict[str, Any]] = []
    for seg in segment_defs.itertuples(index=False):
        origin_key = (seg.route_id, seg.direction, seg.timepoint_stop_id)
        next_key = (seg.route_id, seg.direction, seg.next_timepoint_stop_id)
        if origin_key not in seq_lookup or next_key not in seq_lookup:
            diagnostics["segments_missing_sequence"] += 1
            continue
        start_seq = seq_lookup[origin_key]
        end_seq = seq_lookup[next_key]
        if not np.isfinite(start_seq) or not np.isfinite(end_seq) or end_seq <= start_seq:
            diagnostics["segments_missing_sequence"] += 1
            continue
        candidates.append(
            {
                "route_id": seg.route_id,
                "direction": seg.direction,
                "segment_id": seg.segment_id,
                "timepoint_stop_id": seg.timepoint_stop_id,
                "next_timepoint_stop_id": seg.next_timepoint_stop_id,
                "start_seq": start_seq,
                "end_seq": end_seq,
                "width": end_seq - start_seq,
            }
        )

    kept: list[dict[str, Any]] = []
    if candidates:
        cand_frame = pd.DataFrame(candidates)
        for _, group in cand_frame.groupby(["route_id", "direction"]):
            ordered = group.sort_values(["start_seq", "width"]).to_dict("records")
            last_end = -np.inf
            for cand in ordered:
                if cand["start_seq"] < last_end:
                    diagnostics["duplicate_stop_assignments_prevented"] += 1
                    continue
                kept.append(cand)
                last_end = cand["end_seq"]
                diagnostics["segments_with_sequence"] += 1

    records: list[dict[str, Any]] = []
    for cand in kept:
        members = stop_rows[
            stop_rows["route_id"].eq(cand["route_id"])
            & stop_rows["direction"].eq(cand["direction"])
            & stop_rows["stop_sequence"].between(
                cand["start_seq"], cand["end_seq"], inclusive="left"
            )
        ]
        for stop in members.itertuples(index=False):
            records.append(
                {
                    "route_id": cand["route_id"],
                    "direction": cand["direction"],
                    "direction_id": stop.direction_id,
                    "stop_id": stop.stop_id,
                    "stop_sequence": stop.stop_sequence,
                    "timepoint_stop_id": cand["timepoint_stop_id"],
                    "next_timepoint_stop_id": cand["next_timepoint_stop_id"],
                    "segment_id": cand["segment_id"],
                }
            )
            diagnostics["stop_assignments"] += 1

    mapping = pd.DataFrame(records)
    if not mapping.empty:
        before = len(mapping)
        mapping = mapping.drop_duplicates(
            ["route_id", "direction_id", "stop_id"], keep="first"
        )
        diagnostics["duplicate_stop_assignments_prevented"] += before - len(mapping)
    return mapping, diagnostics


def attach_apc_to_segments(
    apc: pd.DataFrame,
    stop_map: pd.DataFrame,
    direction_crosswalk: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if apc.empty:
        return pd.DataFrame(), {
            "apc_rows": 0,
            "apc_rows_with_direction": 0,
            "apc_rows_with_segment": 0,
            "apc_boarding_share_mapped": np.nan,
        }

    # Prefer direction_id on the stop map when available (APC-sequence mapper).
    if "direction_id" in stop_map.columns:
        joined = apc.merge(
            stop_map[
                [
                    "route_id",
                    "direction_id",
                    "direction",
                    "stop_id",
                    "segment_id",
                    "timepoint_stop_id",
                    "next_timepoint_stop_id",
                ]
            ].drop_duplicates(),
            on=["route_id", "direction_id", "stop_id"],
            how="left",
        )
    else:
        apc_dir = apc.merge(
            direction_crosswalk[["route_id", "direction_id", "direction"]],
            on=["route_id", "direction_id"],
            how="left",
        )
        joined = apc_dir.merge(
            stop_map[
                [
                    "route_id",
                    "direction",
                    "stop_id",
                    "segment_id",
                    "timepoint_stop_id",
                    "next_timepoint_stop_id",
                ]
            ],
            on=["route_id", "direction", "stop_id"],
            how="left",
        )

    boarding_total = float(joined["estimated_boardings"].sum())
    mapped_boardings = float(
        joined.loc[joined["segment_id"].notna(), "estimated_boardings"].sum()
    )
    diagnostics = {
        "apc_rows": int(len(joined)),
        "apc_rows_with_direction": int(joined["direction"].notna().sum())
        if "direction" in joined.columns
        else 0,
        "apc_rows_with_segment": int(joined["segment_id"].notna().sum()),
        "apc_boarding_share_mapped": (
            mapped_boardings / boarding_total if boarding_total else np.nan
        ),
        "mapped_boardings": mapped_boardings,
        "total_boardings": boarding_total,
    }
    mapped = joined[joined["segment_id"].notna()].copy()
    if mapped.empty:
        return pd.DataFrame(), diagnostics
    if "route_unit" not in mapped.columns:
        mapped["route_unit"] = mapped["route_id"].map(canonical_route)
    segment_boardings = (
        mapped.groupby(
            [
                "month",
                "weekday",
                "hour",
                "route_id",
                "route_unit",
                "direction",
                "segment_id",
                "timepoint_stop_id",
                "next_timepoint_stop_id",
            ],
            dropna=False,
        )
        .agg(
            segment_boardings=("estimated_boardings", "sum"),
            stop_count=("stop_id", "nunique"),
            apc_source_rows=("source_row_count", "sum"),
        )
        .reset_index()
    )
    return segment_boardings, diagnostics


def build_mechanism_panel(
    segments: pd.DataFrame, segment_boardings: pd.DataFrame
) -> pd.DataFrame:
    """Join travel time to mapped boardings; exposure is boardings per bus trip.

    Outcome is segment travel time (running + stop delay), not door-open dwell.
    free_fare is treated routes in months through Aug 2024 (fare-free window).
    """
    if segments.empty or segment_boardings.empty:
        return pd.DataFrame()
    panel = segments.merge(
        segment_boardings[
            [
                "month",
                "weekday",
                "hour",
                "route_id",
                "direction",
                "segment_id",
                "segment_boardings",
                "stop_count",
                "apc_source_rows",
            ]
        ],
        on=["month", "weekday", "hour", "route_id", "direction", "segment_id"],
        how="inner",
    )
    panel["treated_route"] = panel["route_unit"].isin(TREATED_UNITS)
    panel["treatment_share"] = panel["month"].map(treatment_share)
    panel["policy_period"] = panel["month"].map(period_label)
    panel["free_fare"] = panel["treated_route"] & panel["month"].le(
        pd.Timestamp(date(PILOT_END.year, PILOT_END.month, 1))
    )
    panel["boardings_per_trip"] = np.where(
        panel["bus_trip_count"] > 0,
        panel["segment_boardings"] / panel["bus_trip_count"],
        np.nan,
    )
    panel["free_x_boardings"] = panel["free_fare"].astype(float) * panel[
        "segment_boardings"
    ]
    panel["free_x_boardings_per_trip"] = panel["free_fare"].astype(float) * panel[
        "boardings_per_trip"
    ]
    panel["primary_sample"] = panel["weekday_peak"].astype(bool)
    panel["measure_is_door_dwell"] = False
    panel["alighting_assumed_unchanged"] = True
    return panel


def validate_panel(panel: pd.DataFrame, join_diagnostics: dict[str, Any]) -> dict[str, Any]:
    if panel.empty:
        return {"rows": 0, "join": join_diagnostics, "unique_keys_ok": True}
    return {
        "rows": int(len(panel)),
        "routes": int(panel["route_id"].nunique()),
        "route_units": int(panel["route_unit"].nunique()),
        "treated_route_units": sorted(
            panel.loc[panel["treated_route"], "route_unit"].astype(str).unique()
        ),
        "months": sorted(panel["month"].dt.strftime("%Y-%m").unique()),
        "primary_sample_rows": int(panel["primary_sample"].sum()),
        "free_fare_rows": int(panel["free_fare"].sum()),
        "mean_segment_boardings": float(panel["segment_boardings"].mean()),
        "mean_boardings_per_trip": float(panel["boardings_per_trip"].mean()),
        "mean_travel_time": float(panel["average_travel_time"].mean()),
        "sample_definition": "weekday peak hours 07-09 and 16-18 only",
        "service_types": sorted(panel["route_type"].dropna().astype(str).unique()),
        "join": join_diagnostics,
        "unique_keys_ok": bool(
            not panel.duplicated(
                [
                    "month",
                    "weekday",
                    "hour",
                    "route_id",
                    "direction",
                    "segment_id",
                ]
            ).any()
        ),
    }


def write_inventory_note(validation: dict[str, Any]) -> None:
    path = REPORT_DIR / "PART2_PANEL_NOTES.md"
    lines = [
        "# Part 2 panel notes",
        "",
        "This panel joins 2024 weekday-peak APC stop/hour boarding estimates to",
        "Local/Limited timepoint-segment travel times for treated routes and",
        "Part 1 selected donors. Stops are assigned to segments using APC",
        "`stop_sequence` between each segment's origin and destination timepoints.",
        "",
        f"- Rows: {validation.get('rows')}",
        f"- Routes: {validation.get('routes')}",
        f"- Primary weekday-peak rows: {validation.get('primary_sample_rows')}",
        f"- Free-fare rows: {validation.get('free_fare_rows')}",
        (
            "- APC boarding share mapped to segments: "
            f"{validation.get('join', {}).get('apc_boarding_share_mapped')}"
        ),
        "- Sample definition: weekday peak hours 07:00–09:59 and 16:00–18:59 only.",
        "- Segment service labels preserve Local, Limited, and pooled cells, but",
        "  APC boardings were aggregated across Local/Limited trip_type; therefore",
        "  the boarding exposure does not support service-type-specific estimates.",
        "",
        "Limitations:",
        "",
        "- APC begins in January 2024, so there is no pre-pilot APC window.",
        "- Identification uses free months on pilot routes versus paid months",
        "  after resumption, plus paid donor routes throughout 2024.",
        "- Segment travel time includes running time and all stop delays, not",
        "  door-open dwell alone.",
        "- Alighting time per passenger is assumed unchanged by fare policy.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _merge_diagnostics(total: dict[str, Any], piece: dict[str, Any]) -> None:
    for key, value in piece.items():
        if key in {"apc_boarding_share_mapped", "mapped_boardings", "total_boardings"}:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value
        elif isinstance(value, list):
            total.setdefault(key, [])
            total[key].extend(value)


def main() -> None:
    # Writes part2_segment_boarding_panel.csv (+ maps/validation). Needs Part 1 donors.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--max-routes", type=int, default=0)
    parser.add_argument(
        "--reduced-form",
        action="store_true",
        help="Also fetch the Jan-Aug 2023/2024 peak segment panel",
    )
    args = parser.parse_args()
    ensure_directories()

    donor_pool = pd.read_csv(PROCESSED_DIR / "final_donor_pool.csv")
    route_ids = analysis_route_ids(donor_pool)
    if args.max_routes:
        treated = [r for routes in SOURCE_ROUTE_IDS.values() for r in routes]
        donors = [r for r in route_ids if r not in treated]
        route_ids = sorted(set(treated)) + donors[
            : max(0, args.max_routes - len(set(treated)))
        ]

    panel_parts: list[pd.DataFrame] = []
    reduced_form_parts: list[pd.DataFrame] = []
    crosswalk_parts: list[pd.DataFrame] = []
    stop_map_parts: list[pd.DataFrame] = []
    join_diagnostics: dict[str, Any] = {
        "apc_rows": 0,
        "apc_rows_with_direction": 0,
        "apc_rows_with_segment": 0,
        "mapped_boardings": 0.0,
        "total_boardings": 0.0,
        "segments_with_sequence": 0,
        "segments_missing_sequence": 0,
        "stop_assignments": 0,
        "routes_processed": [],
        "routes_skipped_empty": [],
        "route_mapping": [],
    }

    with CachedSocrataClient(RAW_DIR, timeout=180.0) as client:
        for index, route_id in enumerate(route_ids, start=1):
            print(f"[{index}/{len(route_ids)}] {route_id}", flush=True)
            segments = normalize_segments(
                fetch_route_segments(client, route_id, refresh=args.refresh)
            )
            if args.reduced_form:
                reduced = normalize_segments(
                    fetch_route_reduced_form_segments(
                        client, route_id, refresh=args.refresh
                    )
                )
                if not reduced.empty:
                    reduced_form_parts.append(reduced)
            apc = normalize_apc(fetch_route_apc(client, route_id, refresh=args.refresh))
            if segments.empty or apc.empty:
                join_diagnostics["routes_skipped_empty"].append(route_id)
                continue
            crosswalk = infer_direction_crosswalk(apc, segments)
            stop_map, map_diag = build_apc_stop_segment_map(apc, segments, crosswalk)
            _merge_diagnostics(join_diagnostics, map_diag)
            crosswalk_parts.append(crosswalk)
            if not stop_map.empty:
                stop_map_parts.append(stop_map)
            boardings, piece = attach_apc_to_segments(apc, stop_map, crosswalk)
            _merge_diagnostics(join_diagnostics, piece)
            coverage = piece.get("apc_boarding_share_mapped")
            join_diagnostics["route_mapping"].append(
                {
                    "route_id": route_id,
                    "route_unit": canonical_route(route_id),
                    "mapped_boardings": piece.get("mapped_boardings", 0.0),
                    "total_boardings": piece.get("total_boardings", 0.0),
                    "boarding_share_mapped": coverage,
                    "below_90_percent": bool(
                        pd.notna(coverage) and float(coverage) < 0.90
                    ),
                }
            )
            join_diagnostics["total_boardings"] += float(
                apc["estimated_boardings"].sum()
            )
            if not boardings.empty:
                join_diagnostics["mapped_boardings"] += float(
                    boardings["segment_boardings"].sum()
                )
            route_panel = build_mechanism_panel(segments, boardings)
            if route_panel.empty:
                join_diagnostics["routes_skipped_empty"].append(route_id)
                continue
            panel_parts.append(route_panel)
            join_diagnostics["routes_processed"].append(route_id)

    panel = pd.concat(panel_parts, ignore_index=True) if panel_parts else pd.DataFrame()
    reduced_form = (
        pd.concat(reduced_form_parts, ignore_index=True)
        if reduced_form_parts
        else pd.DataFrame()
    )
    if not reduced_form.empty:
        reduced_form["treated_route"] = reduced_form["route_unit"].isin(TREATED_UNITS)
        reduced_form["year_2024"] = reduced_form["month"].dt.year.eq(2024)
        reduced_form["treated_x_2024"] = (
            reduced_form["treated_route"].astype(float)
            * reduced_form["year_2024"].astype(float)
        )
        reduced_form["month_of_year"] = reduced_form["month"].dt.month
        reduced_form["segment_time_cell"] = (
            reduced_form["segment_id"]
            + "|"
            + reduced_form["weekday"].astype(str)
            + "|"
            + reduced_form["hour"].astype(str)
        )
        # The Bx18 redesign makes January 2023 non-comparable.
        reduced_form = reduced_form.loc[
            ~(
                reduced_form["route_unit"].eq("BX18AB")
                & reduced_form["month"].eq(pd.Timestamp("2023-01-01"))
            )
        ].copy()
    direction_crosswalk = (
        pd.concat(crosswalk_parts, ignore_index=True)
        if crosswalk_parts
        else pd.DataFrame()
    )
    stop_map = (
        pd.concat(stop_map_parts, ignore_index=True) if stop_map_parts else pd.DataFrame()
    )
    total = join_diagnostics["total_boardings"]
    join_diagnostics["apc_boarding_share_mapped"] = (
        join_diagnostics["mapped_boardings"] / total if total else np.nan
    )
    validation = validate_panel(panel, join_diagnostics)

    panel.to_csv(PROCESSED_DIR / "part2_segment_boarding_panel.csv", index=False)
    if not reduced_form.empty:
        reduced_form.to_csv(
            PROCESSED_DIR / "part2_reduced_form_panel.csv", index=False
        )
    stop_map.to_csv(PROCESSED_DIR / "part2_stop_segment_map.csv", index=False)
    direction_crosswalk.to_csv(
        PROCESSED_DIR / "part2_direction_crosswalk.csv", index=False
    )
    (PROCESSED_DIR / "part2_panel_validation.json").write_text(
        json.dumps(validation, indent=2, default=str), encoding="utf-8"
    )
    write_inventory_note(validation)
    print(json.dumps(validation, indent=2, default=str))


if __name__ == "__main__":
    main()
