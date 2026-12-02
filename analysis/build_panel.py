"""Build the Part 1 route × month × day_type × period panel from open data."""

from __future__ import annotations

import argparse
import calendar
import json
import re
from datetime import date
from typing import Any, Iterable

import pandas as pd

from analysis.config import (
    ANALYSIS_END,
    ANALYSIS_START,
    DATASETS,
    PILOT_END,
    PILOT_START,
    PROCESSED_DIR,
    RAW_DIR,
    REPORT_DIR,
    ROUTE_CROSSWALK,
    TREATED_UNITS,
    ensure_directories,
)
from analysis.socrata import CachedSocrataClient

PANEL_KEYS = ["month", "route_unit", "day_type", "period"]


def canonical_route(route_id: object) -> str:
    """Normalize source route IDs onto stable analysis units (e.g. BX18AB)."""
    route = re.sub(r"\s+", "", str(route_id).upper())
    return ROUTE_CROSSWALK.get(route, route)


def treatment_share(month: pd.Timestamp) -> float:
    """Fraction of calendar days in the month overlapping the fare-free window.

    September 2023 is partial (pilot started the 24th) → 7/30.
    """
    first = date(month.year, month.month, 1)
    last = date(month.year, month.month, calendar.monthrange(month.year, month.month)[1])
    overlap_start = max(first, PILOT_START)
    overlap_end = min(last, PILOT_END)
    treated_days = max(0, (overlap_end - overlap_start).days + 1)
    return treated_days / last.day


def period_label(month: pd.Timestamp) -> str:
    """Map calendar month to pre / transition / pilot / post for SC windows."""
    if month < pd.Timestamp("2023-09-01"):
        return "pre"
    if month == pd.Timestamp("2023-09-01"):
        return "transition"
    if month <= pd.Timestamp("2024-08-01"):
        return "pilot"
    return "post"


def source_ids(values: Iterable[object]) -> str:
    """Join distinct uppercase source route IDs for audit trails."""
    return ";".join(sorted({str(value).upper() for value in values}))


def borough_value(values: pd.Series) -> str | None:
    """Pick a stable borough label when collapsing source rows."""
    valid = values.dropna().astype(str)
    if valid.empty:
        return None
    modes = valid.mode()
    return modes.iloc[0] if not modes.empty else valid.iloc[0]


def is_express_route(route_unit: str) -> bool:
    """True for express/commuter prefixes excluded from the donor pool."""
    return bool(re.match(r"^(BM|BXM|QM|SIM|X)\d", route_unit))


def fetch_sources(
    client: CachedSocrataClient, *, refresh: bool
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Download speed, service, and 2024 APC aggregates used by Part 1."""
    metadata = {
        key: client.metadata(source["id"], refresh=refresh)
        for key, source in DATASETS.items()
    }
    speed = client.query(
        DATASETS["route_speed"]["id"],
        params={
            "$select": (
                "month,borough,day_type,trip_type,route_id,period,"
                "total_operating_time,total_mileage,average_speed"
            ),
            "$where": (
                f"month between '{ANALYSIS_START}' and '{ANALYSIS_END}' "
                "and route_id <> 'ALL'"
            ),
            "$order": "month,route_id,day_type,period",
        },
        cache_name="route_speed_analysis_window",
        refresh=refresh,
    )
    service = client.query(
        DATASETS["service_delivered"]["id"],
        params={
            "$select": (
                "month,borough,day_type,trip_type,route_id,period,"
                "actual_number_of_buses,scheduled_number_of_buses,service_delivered"
            ),
            "$where": (
                f"month between '{ANALYSIS_START}' and '{ANALYSIS_END}' "
                "and route_id <> 'ALL'"
            ),
            "$order": "month,route_id,day_type,period",
        },
        cache_name="service_delivered_analysis_window",
        refresh=refresh,
    )
    apc = client.query(
        DATASETS["apc_stop_ridership"]["id"],
        params={
            "$select": (
                "month,weekday,route_id,"
                "sum(estimated_ridership) as apc_boarding_index,"
                "count(*) as source_row_count,"
                "count(estimated_ridership) as nonnull_ridership_rows"
            ),
            "$where": (
                "month between '2024-01-01T00:00:00' "
                "and '2024-12-31T23:59:59' and route_id <> 'ALL'"
            ),
            "$group": "month,weekday,route_id",
            "$order": "month,route_id,weekday",
        },
        cache_name="apc_route_month_weekday_2024",
        refresh=refresh,
    )
    return {"route_speed": speed, "service_delivered": service, "apc": apc}, metadata


def build_speed_panel(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Collapse source route IDs to route_unit; recompute mph from miles/hours."""
    frame = pd.DataFrame(rows)
    frame = frame[frame["route_id"].astype(str).str.upper().ne("ALL")].copy()
    frame["month"] = pd.to_datetime(frame["month"]).dt.to_period("M").dt.to_timestamp()
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    frame["day_type"] = pd.to_numeric(frame["day_type"], errors="coerce").astype("Int64")
    for column in ("total_operating_time", "total_mileage", "average_speed"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # Sum components before dividing so Bx18 / S46_S96 combinations stay valid.
    grouped = (
        frame.groupby(PANEL_KEYS, dropna=False)
        .agg(
            borough=("borough", borough_value),
            source_route_ids=("route_id", source_ids),
            source_speed_rows=("route_id", "size"),
            total_operating_time=("total_operating_time", "sum"),
            total_mileage=("total_mileage", "sum"),
        )
        .reset_index()
    )
    grouped["average_speed_mph"] = (
        grouped["total_mileage"] / grouped["total_operating_time"]
    )
    return grouped


def build_service_panel(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Collapse Service Delivered trips onto route_unit × month × day_type × period."""
    frame = pd.DataFrame(rows)
    frame = frame[frame["route_id"].astype(str).str.upper().ne("ALL")].copy()
    frame["month"] = pd.to_datetime(frame["month"]).dt.to_period("M").dt.to_timestamp()
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    frame["day_type"] = pd.to_numeric(frame["day_type"], errors="coerce").astype("Int64")
    for column in ("actual_number_of_buses", "scheduled_number_of_buses"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    grouped = (
        frame.groupby(PANEL_KEYS, dropna=False)
        .agg(
            service_source_route_ids=("route_id", source_ids),
            source_service_rows=("route_id", "size"),
            actual_peak_trips=("actual_number_of_buses", "sum"),
            scheduled_peak_trips=("scheduled_number_of_buses", "sum"),
        )
        .reset_index()
    )
    grouped["service_delivered_ratio"] = (
        grouped["actual_peak_trips"] / grouped["scheduled_peak_trips"]
    )
    return grouped


def add_design_fields(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach treatment flags, primary-sample mask, and a coarse donor screen."""
    panel = panel.copy()
    panel["treated_route"] = panel["route_unit"].isin(TREATED_UNITS)
    panel["treatment_share"] = panel["month"].map(treatment_share)
    panel["pilot_month"] = panel["month"].between("2023-10-01", "2024-08-01")
    panel["transition_month"] = panel["month"].eq(pd.Timestamp("2023-09-01"))
    panel["policy_period"] = panel["month"].map(period_label)
    # Bx18 redesign month mixes old + new IDs; drop from primary estimation.
    panel["route_redesign_transition"] = panel["route_unit"].eq(
        "BX18AB"
    ) & panel["month"].eq(pd.Timestamp("2023-01-01"))
    panel["analysis_excluded"] = panel["route_redesign_transition"]
    # Part 1 SC uses weekday peak only (day_type=1, period=Peak).
    panel["primary_sample"] = (
        panel["day_type"].eq(1)
        & panel["period"].eq("Peak")
        & ~panel["analysis_excluded"]
    )
    panel["reliability_outcome_included"] = False

    # Preliminary donor flag: untreated, non-express, ≥10 of 12 pre months.
    # estimate_part1.freeze_donor_pool applies borough / spillover / distance cuts.
    pre_primary = panel[
        panel["primary_sample"]
        & panel["month"].between("2022-09-01", "2023-08-01")
        & panel["average_speed_mph"].notna()
    ]
    pre_counts = pre_primary.groupby("route_unit")["month"].nunique()
    eligible_units = {
        route
        for route, count in pre_counts.items()
        if count >= 10 and route not in TREATED_UNITS and not is_express_route(route)
    }
    panel["donor_eligible"] = panel["route_unit"].isin(eligible_units)
    return panel


def build_apc_bridge(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """2024 APC boarding index only — explicitly not total ridership Q."""
    frame = pd.DataFrame(rows)
    frame = frame[frame["route_id"].astype(str).str.upper().ne("ALL")].copy()
    frame["month"] = pd.to_datetime(frame["month"]).dt.to_period("M").dt.to_timestamp()
    frame["route_id"] = frame["route_id"].astype(str).str.upper()
    frame["route_unit"] = frame["route_id"].map(canonical_route)
    weekday_number = {
        "monday": 1,
        "tuesday": 1,
        "wednesday": 1,
        "thursday": 1,
        "friday": 1,
        "saturday": 2,
        "sunday": 2,
    }
    frame["day_type"] = frame["weekday"].str.lower().map(weekday_number).astype("Int64")
    for column in ("apc_boarding_index", "source_row_count", "nonnull_ridership_rows"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    bridge = (
        frame.groupby(["month", "route_unit", "day_type"], dropna=False)
        .agg(
            source_route_ids=("route_id", source_ids),
            represented_weekdays=("weekday", "nunique"),
            apc_boarding_index=("apc_boarding_index", "sum"),
            source_row_count=("source_row_count", "sum"),
            nonnull_ridership_rows=("nonnull_ridership_rows", "sum"),
        )
        .reset_index()
    )
    bridge["treated_route"] = bridge["route_unit"].isin(TREATED_UNITS)
    bridge["measure_is_total_q"] = False
    bridge["measure_status"] = "incomplete_apc_boarding_index"
    bridge["policy_period"] = bridge["month"].map(period_label)
    bridge["reliability_outcome_included"] = False
    return bridge


def make_inventory(
    sources: dict[str, list[dict[str, Any]]],
    metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize downloaded coverage and fields for each configured dataset."""
    inventory: dict[str, Any] = {}
    for key, spec in DATASETS.items():
        meta = metadata[key]
        entry: dict[str, Any] = {
            "dataset_id": spec["id"],
            "name": spec["name"],
            "role": spec["role"],
            "metadata_description": meta.get("description"),
            "fields": [
                {
                    "name": column.get("name"),
                    "field": column.get("fieldName"),
                    "type": column.get("dataTypeName"),
                }
                for column in meta.get("columns", [])
            ],
        }
        source_key = "apc" if key == "apc_stop_ridership" else key
        if source_key in sources:
            frame = pd.DataFrame(sources[source_key])
            entry["downloaded_rows"] = len(frame)
            if "month" in frame:
                dates = pd.to_datetime(frame["month"], errors="coerce")
                entry["downloaded_min_month"] = dates.min().strftime("%Y-%m")
                entry["downloaded_max_month"] = dates.max().strftime("%Y-%m")
            if "route_id" in frame:
                entry["downloaded_route_ids"] = int(frame["route_id"].nunique())
            entry["downloaded_null_cells"] = {
                column: int(frame[column].isna().sum()) for column in frame.columns
            }
        inventory[key] = entry
    return inventory


def validate(
    panel: pd.DataFrame, apc: pd.DataFrame, raw_sources: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Run structural checks on the Part 1 panel before estimation."""
    duplicate_keys = int(panel.duplicated(PANEL_KEYS).sum())
    nonpositive_speeds = int((panel["average_speed_mph"] <= 0).sum())
    invalid_ratios = int(
        (
            panel["service_delivered_ratio"].notna()
            & (panel["service_delivered_ratio"] < 0)
        ).sum()
    )
    expected_months = pd.period_range("2022-09", "2024-12", freq="M").size
    primary = panel[panel["primary_sample"]]
    coverage = (
        primary.groupby(["route_unit", "treated_route"])
        .agg(
            observed_months=("month", "nunique"),
            min_month=("month", "min"),
            max_month=("month", "max"),
            speed_nonmissing=("average_speed_mph", lambda values: int(values.notna().sum())),
            service_nonmissing=(
                "service_delivered_ratio",
                lambda values: int(values.notna().sum()),
            ),
        )
        .reset_index()
    )
    treated_coverage = coverage[coverage["treated_route"]].copy()
    treated_coverage["min_month"] = treated_coverage["min_month"].dt.strftime("%Y-%m")
    treated_coverage["max_month"] = treated_coverage["max_month"].dt.strftime("%Y-%m")
    primary_missing_service = int(
        panel.loc[panel["primary_sample"], "service_delivered_ratio"].isna().sum()
    )
    apc_source_rows = int(apc["source_row_count"].sum())
    apc_nonnull_rows = int(apc["nonnull_ridership_rows"].sum())

    bx_rows = pd.DataFrame(raw_sources["route_speed"])
    bx_rows["month"] = pd.to_datetime(bx_rows["month"]).dt.strftime("%Y-%m")
    bx_transition = (
        bx_rows[
            bx_rows["route_id"].astype(str).str.upper().isin({"BX18", "BX18A", "BX18B"})
        ]
        .groupby("month")["route_id"]
        .apply(source_ids)
        .to_dict()
    )
    result = {
        "status": "pass"
        if (
            duplicate_keys == 0
            and nonpositive_speeds == 0
            and invalid_ratios == 0
            and not panel["route_unit"].eq("ALL").any()
        )
        else "fail",
        "panel_rows": len(panel),
        "panel_route_units": int(panel["route_unit"].nunique()),
        "panel_months": int(panel["month"].nunique()),
        "expected_analysis_months": expected_months,
        "duplicate_panel_keys": duplicate_keys,
        "nonpositive_speeds": nonpositive_speeds,
        "negative_service_ratios": invalid_ratios,
        "primary_sample_rows": int(panel["primary_sample"].sum()),
        "primary_rows_missing_service": primary_missing_service,
        "donor_units": int(panel.loc[panel["donor_eligible"], "route_unit"].nunique()),
        "treated_primary_coverage": treated_coverage.to_dict(orient="records"),
        "missing_treated_units": sorted(
            TREATED_UNITS - set(treated_coverage["route_unit"])
        ),
        "aggregate_all_route_present": bool(panel["route_unit"].eq("ALL").any()),
        "bx18_january_2023_excluded_from_analysis": bool(
            panel.loc[
                panel["route_unit"].eq("BX18AB")
                & panel["month"].eq(pd.Timestamp("2023-01-01")),
                "analysis_excluded",
            ].all()
        ),
        "bx18_source_ids_by_month": bx_transition,
        "apc_rows": len(apc),
        "apc_min_month": apc["month"].min().strftime("%Y-%m"),
        "apc_max_month": apc["month"].max().strftime("%Y-%m"),
        "apc_measure_is_total_q": False,
        "apc_source_rows": apc_source_rows,
        "apc_nonnull_ridership_rows": apc_nonnull_rows,
        "apc_null_ridership_rows": apc_source_rows - apc_nonnull_rows,
        "apc_nonnull_rate": apc_nonnull_rows / apc_source_rows,
        "transition_treatment_share": treatment_share(pd.Timestamp("2023-09-01")),
        "reliability_outcomes_included": False,
    }
    return result


def write_route_crosswalk() -> None:
    """Persist the treated-route ID collapses used throughout the pipeline."""
    rows = [
        {
            "source_route_id": "BX18",
            "route_unit": "BX18AB",
            "reason": "Pre-redesign route; January 2023 is excluded from estimation",
        },
        {
            "source_route_id": "BX18A",
            "route_unit": "BX18AB",
            "reason": "Post-redesign branch of treated corridor",
        },
        {
            "source_route_id": "BX18B",
            "route_unit": "BX18AB",
            "reason": "Post-redesign branch of treated corridor",
        },
        {
            "source_route_id": "S46",
            "route_unit": "S46_S96",
            "reason": "Local member of treated local/limited pair",
        },
        {
            "source_route_id": "S96",
            "route_unit": "S46_S96",
            "reason": "Limited member of treated local/limited pair",
        },
    ]
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "route_crosswalk.csv", index=False)


def write_inventory_markdown(inventory: dict[str, Any]) -> None:
    """Emit dataset inventory fields only (no interpretive narrative)."""
    lines = [
        "# Part 1 dataset inventory",
        "",
        "analysis_window: 2022-09 through 2024-12",
        "",
    ]
    for entry in inventory.values():
        lines.extend(
            [
                f"## {entry['name']} (`{entry['dataset_id']}`)",
                "",
                f"- role: {entry['role']}",
                f"- downloaded_rows: {entry.get('downloaded_rows', 'metadata only')}",
                (
                    "- downloaded_coverage: "
                    f"{entry.get('downloaded_min_month', 'not downloaded')} to "
                    f"{entry.get('downloaded_max_month', 'not downloaded')}"
                ),
                f"- downloaded_route_ids: {entry.get('downloaded_route_ids', 'n/a')}",
                "- fields: "
                + ", ".join(
                    field["field"] for field in entry["fields"] if field["field"]
                ),
                "",
            ]
        )
    (REPORT_DIR / "DATA_INVENTORY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    # Outputs: route_month_period_panel.csv (+ APC bridge, inventory, validation).
    parser = argparse.ArgumentParser(description="Build the Part 1 route-period panel")
    parser.add_argument("--refresh", action="store_true", help="Ignore source cache")
    args = parser.parse_args()
    ensure_directories()

    with CachedSocrataClient(RAW_DIR) as client:
        sources, metadata = fetch_sources(client, refresh=args.refresh)

    speed = build_speed_panel(sources["route_speed"])
    service = build_service_panel(sources["service_delivered"])
    panel = add_design_fields(speed.merge(service, on=PANEL_KEYS, how="left"))
    apc = build_apc_bridge(sources["apc"])
    inventory = make_inventory(sources, metadata)
    checks = validate(panel, apc, sources)

    panel.to_csv(PROCESSED_DIR / "route_month_period_panel.csv", index=False)
    apc.to_csv(PROCESSED_DIR / "route_month_apc_bridge.csv", index=False)
    write_route_crosswalk()
    (REPORT_DIR / "data_inventory.json").write_text(
        json.dumps(inventory, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "panel_validation.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    write_inventory_markdown(inventory)

    print(json.dumps(checks, indent=2))
    if checks["status"] != "pass" or checks["missing_treated_units"]:
        raise SystemExit("Panel validation failed; inspect reports/panel_validation.json")


if __name__ == "__main__":
    main()
