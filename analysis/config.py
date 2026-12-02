"""Shared paths, pilot calendar, Socrata dataset IDs, and treated route units."""

from __future__ import annotations

from datetime import date
from pathlib import Path

# All analysis modules resolve inputs/outputs relative to the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

# Inclusive analysis window; pilot calendar dates (not monthly labels).
ANALYSIS_START = "2022-09-01T00:00:00"
ANALYSIS_END = "2024-12-31T23:59:59"
PILOT_START = date(2023, 9, 24)
PILOT_END = date(2024, 8, 31)

# Open-data sources on data.ny.gov; ids feed CachedSocrataClient queries.
DATASETS = {
    "route_speed": {
        "id": "cudb-vcni",
        "name": "MTA Bus Speeds: Beginning 2015",
        "role": "Primary route travel-performance outcome",
    },
    "service_delivered": {
        "id": "6qwi-vjde",
        "name": "MTA Bus Service Delivered: Beginning 2015",
        "role": "Effective service quantity B; not a reliability outcome",
    },
    "apc_stop_ridership": {
        "id": "fvdm-uavx",
        "name": "MTA Bus Stop Ridership Estimates: Beginning 2024",
        "role": "Incomplete APC boarding index; not total route ridership Q",
    },
    "segment_speed": {
        "id": "58t6-89vi",
        "name": "MTA Bus Route Segment Speeds: 2023-2024",
        "role": "Later segment travel-time mechanism analysis",
    },
    "paid_ridership": {
        "id": "kv7t-n8in",
        "name": "MTA Bus Hourly Ridership: 2020-2024",
        "role": "Paid entries only; invalid as treated-route Q while fare-free",
    },
    "schedule_2023": {
        "id": "x5mx-4rfs",
        "name": "MTA Bus Schedules 2023",
        "role": "Future all-day scheduled-trip construction from origin rows",
    },
    "schedule_2024": {
        "id": "udt9-hvjq",
        "name": "MTA Bus Schedules 2024",
        "role": "Future all-day scheduled-trip construction from origin rows",
    },
}

# Route IDs are normalized to uppercase before lookup.
# Bx18 branches and S46/S96 collapse to stable analysis units.
ROUTE_CROSSWALK = {
    "BX18": "BX18AB",
    "BX18A": "BX18AB",
    "BX18B": "BX18AB",
    "S46": "S46_S96",
    "S96": "S46_S96",
}

TREATED_UNITS = frozenset({"B60", "BX18AB", "M116", "Q4", "S46_S96"})


def ensure_directories() -> None:
    """Create raw, processed, and reports directories if missing."""
    for path in (RAW_DIR, PROCESSED_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)
