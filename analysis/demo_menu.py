"""Interactive terminal menu for a Colab / local live demo.

Prefer existing analysis helpers and processed panels. Full raw rebuilds are
intentionally out of scope. Non-interactive: ``python -m analysis.demo_menu --choice N``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import httpx
import pandas as pd

from analysis.config import (
    ANALYSIS_START,
    DATASETS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    REPORT_DIR,
    TREATED_UNITS,
    ensure_directories,
)
from analysis.socrata import BASE_URL, CachedSocrataClient

MENU_ITEMS: list[tuple[str, str]] = [
    ("1", "Setup / verify paths & processed data sizes"),
    ("2", "Run Part 1 estimate from processed panel (fast)"),
    ("3", "Run ridge / regularized synth (demo; no placebos)"),
    ("4", "Run Part 2 mechanism from processed panel"),
    ("5", "Optional: Socrata smoke test (small pull only)"),
    ("6", "Quit"),
]

KEY_PROCESSED = [
    "route_month_period_panel.csv",
    "final_donor_pool.csv",
    "part1_synthetic_summary.csv",
    "part2_segment_boarding_panel.csv",
    "part2_mechanism_estimates.csv",
    "regularized_synth_comparison.csv",
]


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def setup_verify() -> int:
    """Print repo paths and sizes of key processed files."""
    ensure_directories()
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"PROCESSED_DIR: {PROCESSED_DIR}  exists={PROCESSED_DIR.is_dir()}")
    print(f"RAW_DIR:       {RAW_DIR}  exists={RAW_DIR.is_dir()}")
    print(f"REPORT_DIR:    {REPORT_DIR}  exists={REPORT_DIR.is_dir()}")
    print(f"cwd:           {Path.cwd()}")
    print()
    missing: list[str] = []
    print("Processed files:")
    for name in KEY_PROCESSED:
        path = PROCESSED_DIR / name
        if path.exists():
            size = path.stat().st_size
            print(f"  OK  {name:42s} {_fmt_bytes(size):>10s}")
        else:
            missing.append(name)
            print(f"  MISSING  {name}")
    if missing:
        print(f"\nMissing {len(missing)} file(s). Clone/pull the full repo or rebuild panels.")
        return 1
    panel = PROCESSED_DIR / "route_month_period_panel.csv"
    rows = sum(1 for _ in panel.open(encoding="utf-8")) - 1
    print(f"\nroute_month_period_panel rows≈{rows:,}")
    print(f"treated units: {', '.join(sorted(TREATED_UNITS))}")
    print("Setup OK.")
    return 0


def run_part1_fast() -> int:
    """Refit classical SC on the committed panel + donor pool (no Socrata)."""
    from analysis.estimate_part1 import (
        OUTCOMES,
        fit_synthetic,
        load_primary_panel,
        summarize_fit,
    )

    panel_path = PROCESSED_DIR / "route_month_period_panel.csv"
    donor_path = PROCESSED_DIR / "final_donor_pool.csv"
    if not panel_path.exists() or not donor_path.exists():
        print("Need route_month_period_panel.csv and final_donor_pool.csv in data/processed/.")
        return 1

    t0 = time.time()
    primary = load_primary_panel(panel_path)
    donor_pool = pd.read_csv(donor_path)
    summary_rows: list[dict] = []
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated) & donor_pool["selected_final"],
            "donor_route",
        ].tolist()
        if len(donors) < 5:
            print(f"Too few selected donors for {treated}: {len(donors)}")
            return 1
        for outcome, indexed in OUTCOMES.items():
            fit = fit_synthetic(
                primary,
                treated,
                donors,
                outcome,
                index_to_pre_mean=indexed,
            )
            summary_rows.append(summarize_fit(fit))

    summaries = pd.DataFrame(summary_rows)
    out = PROCESSED_DIR / "part1_synthetic_summary_demo.csv"
    summaries.to_csv(out, index=False)
    speed = summaries[summaries["outcome"].eq("average_speed_mph")].copy()
    cols = ["treated_route", "pilot_effect_pct", "post_effect_pct", "pre_rmspe_pct"]
    print(speed[cols].to_string(index=False))
    mean_pilot = float(speed["pilot_effect_pct"].mean())
    print(f"\nFive-route mean pilot speed effect: {mean_pilot:+.2f}%")
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}  ({time.time() - t0:.1f}s)")
    print("Note: placebos / full report → python -m analysis.estimate_part1 (needs Socrata cache).")
    return 0


def run_ridge_demo() -> int:
    """CV ridge SC for speed only; skip in-space placebos for demo latency."""
    from analysis.estimate_part1 import (
        PRE_END,
        PRE_START,
        load_primary_panel,
    )
    from analysis.regularized_synth import fit_ridge, leave_one_month_out_cv

    panel_path = PROCESSED_DIR / "route_month_period_panel.csv"
    donor_path = PROCESSED_DIR / "final_donor_pool.csv"
    baseline_path = PROCESSED_DIR / "part1_synthetic_summary.csv"
    if not panel_path.exists() or not donor_path.exists():
        print("Need route_month_period_panel.csv and final_donor_pool.csv.")
        return 1
    if not baseline_path.exists():
        print("Need part1_synthetic_summary.csv (run menu item 2 or full Part 1 first).")
        return 1

    t0 = time.time()
    primary = load_primary_panel(panel_path)
    donor_pool = pd.read_csv(donor_path)
    baseline = pd.read_csv(baseline_path)
    baseline = baseline[baseline["outcome"].eq("average_speed_mph")].set_index(
        "treated_route"
    )

    rows: list[dict] = []
    for treated in sorted(TREATED_UNITS):
        donors = donor_pool.loc[
            donor_pool["treated_route"].eq(treated) & donor_pool["passes_hard_rules"],
            "donor_route",
        ].tolist()
        values = primary.pivot(
            index="month", columns="route_unit", values="average_speed_mph"
        )[[treated, *donors]].sort_index()
        pre = values.index.to_series().between(PRE_START, PRE_END)
        pre &= values[treated].notna()
        y_pre = values.loc[pre, treated].to_numpy(dtype=float)
        x_pre = values.loc[pre, donors].to_numpy(dtype=float)
        penalty, _cv = leave_one_month_out_cv(y_pre, x_pre)
        fit = fit_ridge(primary, treated, donors, penalty)
        base = float(baseline.loc[treated, "pilot_effect_pct"])
        rows.append(
            {
                "treated_route": treated,
                "baseline_effect_pct": base,
                "ridge_effect_pct": fit.pilot_effect_pct,
                "selected_lambda": penalty,
                "hard_rule_donors": len(donors),
                "optimizer_success": fit.optimizer_success,
            }
        )
        print(
            f"{treated}: baseline={base:+.2f}%  ridge={fit.pilot_effect_pct:+.2f}%  "
            f"λ={penalty:g}  donors={len(donors)}"
        )

    comparison = pd.DataFrame(rows)
    out = PROCESSED_DIR / "regularized_synth_comparison_demo.csv"
    comparison.to_csv(out, index=False)
    print(f"\nWrote {out.relative_to(PROJECT_ROOT)}  ({time.time() - t0:.1f}s)")
    print("Demo skips regularized placebos (slow). Full run: python -m analysis.regularized_synth")
    return 0


def run_part2_mechanism() -> int:
    """Primary Part 2 boarding × free interaction from the segment panel."""
    from analysis.estimate_part2 import fit_mechanism, result_row

    panel_path = PROCESSED_DIR / "part2_segment_boarding_panel.csv"
    if not panel_path.exists():
        print("Need part2_segment_boarding_panel.csv in data/processed/.")
        return 1

    t0 = time.time()
    panel = pd.read_csv(panel_path, parse_dates=["month"])
    panel["free_fare"] = panel["free_fare"].astype(bool)
    panel["treated_route"] = panel["treated_route"].astype(bool)
    panel["primary_sample"] = panel["primary_sample"].astype(bool)
    if "route_type" not in panel.columns:
        panel["route_type"] = "Pooled Local/Limited"
    panel["denominator_compatible"] = panel["bus_trip_count"].ge(5) & panel[
        "boardings_per_trip"
    ].le(100)
    primary_mask = panel["primary_sample"] & panel["denominator_compatible"]

    primary = fit_mechanism(
        panel,
        name="primary_peak_denominator_compatible_bpt",
        sample_mask=primary_mask,
        notes="Demo primary weekday-peak specification",
    )
    row = result_row(primary)
    # Interaction is stored in minutes in result_row; also show seconds.
    beta_min = float(row["beta_free_x_boardings"])
    se_min = float(row["se_free_x_boardings"])
    ci_lo = float(row["ci95_low"])
    ci_hi = float(row["ci95_high"])
    print(
        json.dumps(
            {
                "specification": row["specification"],
                "n": row["n"],
                "beta_interaction_minutes": round(beta_min, 4),
                "beta_interaction_seconds": round(60 * beta_min, 2),
                "se_minutes": round(se_min, 4),
                "ci95_seconds": [round(60 * ci_lo, 2), round(60 * ci_hi, 2)],
                "t": round(float(row["t_free_x_boardings"]), 3),
            },
            indent=2,
        )
    )
    out = PROCESSED_DIR / "part2_mechanism_estimates_demo.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}  ({time.time() - t0:.1f}s)")
    print("Full suite (placebos, gates): python -m analysis.estimate_part2")
    return 0


def socrata_smoke() -> int:
    """Metadata + one small page from route speeds. Not a panel rebuild."""
    ensure_directories()
    dataset = DATASETS["route_speed"]
    t0 = time.time()
    try:
        with CachedSocrataClient(RAW_DIR) as client:
            meta = client.metadata(dataset["id"])
            print(f"dataset: {meta.get('name')} ({dataset['id']})")
            # One-shot page — do not use CachedSocrataClient.query (full pagination).
            # day_type is coded (1/2), not a weekday label — keep the filter simple.
            response = client.client.get(
                f"{BASE_URL}/resource/{dataset['id']}.json",
                params={
                    "$select": "month,borough,route_id,period,day_type,average_speed",
                    "$where": (
                        f"month >= '{ANALYSIS_START}' and route_id='B60' "
                        "and period='Peak'"
                    ),
                    "$order": "month",
                    "$limit": "5",
                },
            )
            response.raise_for_status()
            rows = response.json()
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        print(f"Socrata smoke failed: {exc}")
        print("Network or rate limit issue — skip this item; processed panels still work.")
        return 1

    print(f"sample rows: {len(rows)}")
    for row in rows[:5]:
        print(
            f"  {row.get('month')}  {row.get('route_id')}  "
            f"{row.get('period')}  speed={row.get('average_speed')}"
        )
    print(f"OK ({time.time() - t0:.1f}s). This is not a full rebuild.")
    return 0


ACTIONS: dict[str, Callable[[], int]] = {
    "1": setup_verify,
    "2": run_part1_fast,
    "3": run_ridge_demo,
    "4": run_part2_mechanism,
    "5": socrata_smoke,
}


def print_menu() -> None:
    print()
    print("MTA fare-free demo menu")
    print("-" * 40)
    for key, label in MENU_ITEMS:
        print(f"  {key}. {label}")
    print("-" * 40)


def run_choice(choice: str) -> int:
    choice = choice.strip()
    if choice == "6":
        print("Quit.")
        return 0
    action = ACTIONS.get(choice)
    if action is None:
        print(f"Unknown choice: {choice!r}. Enter 1–6.")
        return 2
    print(f"\n>>> {dict(MENU_ITEMS)[choice]}")
    return action()


def interactive_loop() -> int:
    while True:
        print_menu()
        try:
            choice = input("Enter number: ").strip()
        except EOFError:
            print("\nEOF — quit.")
            return 0
        except KeyboardInterrupt:
            print("\nInterrupted — quit.")
            return 0
        code = run_choice(choice)
        if choice == "6":
            return code
        if code != 0:
            print(f"(item exited with code {code})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Colab/local demo menu for mta-fare-free analysis"
    )
    parser.add_argument(
        "--choice",
        type=str,
        help="Run one menu item non-interactively (1–6), then exit",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Show menu, read one choice from stdin, then exit",
    )
    args = parser.parse_args(argv)

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        print(
            f"Warning: cwd is {Path.cwd()}, PROJECT_ROOT is {PROJECT_ROOT}. "
            "Prefer: cd to the repo root so python -m analysis.* resolves."
        )

    if args.choice is not None:
        return run_choice(args.choice)
    if args.once:
        print_menu()
        try:
            choice = input("Enter number: ").strip()
        except EOFError:
            print("\nEOF — quit.")
            return 0
        return run_choice(choice)
    return interactive_loop()


if __name__ == "__main__":
    sys.exit(main())
