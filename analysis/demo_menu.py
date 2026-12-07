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
    ("3", "Run ridge / regularized synth — all five routes (demo; no placebos)"),
    ("4", "Run ridge / regularized synth — B60 only (fast NNLS)"),
    ("5", "Run Part 2 mechanism from processed panel"),
    ("6", "Optional: Socrata smoke test (small pull only)"),
    ("7", "Quit"),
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


def _ridge_pre_matrices(
    primary: pd.DataFrame, treated: str, donors: list[str]
) -> tuple[object, object]:
    """Pre-period outcome / donor matrices for ridge CV (processed panel only)."""
    from analysis.estimate_part1 import PRE_END, PRE_START

    values = primary.pivot(
        index="month", columns="route_unit", values="average_speed_mph"
    )[[treated, *donors]].sort_index()
    pre = values.index.to_series().between(PRE_START, PRE_END)
    pre &= values[treated].notna()
    y_pre = values.loc[pre, treated].to_numpy(dtype=float)
    x_pre = values.loc[pre, donors].to_numpy(dtype=float)
    return y_pre, x_pre


def run_ridge_demo() -> int:
    """CV ridge SC for all five routes; skip in-space placebos for demo latency."""
    from analysis.estimate_part1 import load_primary_panel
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
        y_pre, x_pre = _ridge_pre_matrices(primary, treated, donors)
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
            f"ν={penalty:g}  donors={len(donors)}"
        )

    comparison = pd.DataFrame(rows)
    out = PROCESSED_DIR / "regularized_synth_comparison_demo.csv"
    comparison.to_csv(out, index=False)
    print(f"\nWrote {out.relative_to(PROJECT_ROOT)}  ({time.time() - t0:.1f}s)")
    print("Demo skips regularized placebos (slow). Full run: python -m analysis.regularized_synth")
    return 0


def run_ridge_b60_demo(solver: str | None = None) -> int:
    """B60-only CV ridge SC + treated-vs-synthetic figure (talk path)."""
    from analysis.estimate_part1 import load_primary_panel
    from analysis.regularized_synth import (
        fit_ridge,
        leave_one_month_out_cv,
        resolve_ridge_solver,
    )
    from analysis.viz_demo import plot_part1_ridge_sc_paths_b60

    treated = "B60"
    solver = resolve_ridge_solver(solver)
    panel_path = PROCESSED_DIR / "route_month_period_panel.csv"
    donor_path = PROCESSED_DIR / "final_donor_pool.csv"
    baseline_path = PROCESSED_DIR / "part1_synthetic_summary.csv"
    prior_path = PROCESSED_DIR / "regularized_synth_comparison.csv"
    if not panel_path.exists() or not donor_path.exists():
        print("Need route_month_period_panel.csv and final_donor_pool.csv.")
        return 1

    print(
        f"Nugget 3 live path — ridge SC code demo ({solver} ≡ simplex ridge)\n"
        "  for ν in grid:\n"
        "    LOO pre months: build C → nnls → w = v/sum(v); score held-out\n"
        "  ν* = largest ν within 1 SE of min CV MSE\n"
        "  refit ŵ on all pre months; plot actual vs synthetic through pilot/post\n"
        "  (pilot/post never enter ν choice)\n"
        "  SLSQP fallback: --solver slsqp or MTA_RIDGE_SOLVER=slsqp\n"
    )

    t0 = time.time()
    primary = load_primary_panel(panel_path)
    donor_pool = pd.read_csv(donor_path)
    donors = donor_pool.loc[
        donor_pool["treated_route"].eq(treated) & donor_pool["passes_hard_rules"],
        "donor_route",
    ].tolist()
    if len(donors) < 5:
        print(f"Too few hard-rule donors for {treated}: {len(donors)}")
        return 1

    y_pre, x_pre = _ridge_pre_matrices(primary, treated, donors)
    print(
        f"{treated}: {len(donors)} hard-rule donors, "
        f"{len(y_pre)} pre months — {solver} ridge CV + refit"
    )
    penalty, cv_scores = leave_one_month_out_cv(y_pre, x_pre, method=solver)
    fit = fit_ridge(primary, treated, donors, penalty, method=solver)
    fig_path = plot_part1_ridge_sc_paths_b60(
        monthly=fit.monthly,
        penalty=penalty,
        effect=fit.pilot_effect_pct,
    )
    elapsed = time.time() - t0

    baseline_effect = None
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path)
        speed = baseline[baseline["outcome"].eq("average_speed_mph")].set_index(
            "treated_route"
        )
        if treated in speed.index:
            baseline_effect = float(speed.loc[treated, "pilot_effect_pct"])

    prior_lambda = prior_effect = None
    if prior_path.exists():
        prior = pd.read_csv(prior_path).set_index("treated_route")
        if treated in prior.index:
            prior_lambda = float(prior.loc[treated, "selected_lambda"])
            prior_effect = float(prior.loc[treated, "ridge_effect_pct"])

    selected = cv_scores.loc[cv_scores["selected"]].iloc[0]
    print(
        f"selected ν={penalty:g}  (CV MSE={selected['cv_mse']:.6g}, "
        f"1-SE rule on pre months only)"
    )
    if baseline_effect is not None:
        print(f"baseline SC effect: {baseline_effect:+.2f}%")
    print(
        f"ridge ATT (pilot):  {fit.pilot_effect_pct:+.4f}%  "
        f"pre RMSPE={fit.pre_rmspe_pct:.2f}% of baseline"
    )
    if prior_effect is not None and prior_lambda is not None:
        print(
            f"prior committed ridge: ν={prior_lambda:g}, "
            f"ATT={prior_effect:+.4f}%  "
            f"(ΔATT={fit.pilot_effect_pct - prior_effect:+.4f} pp)"
        )
    print(
        f"effective donors={1 / float(fit.weights @ fit.weights):.1f}  "
        f"max weight={float(fit.weights.max()):.3f}  "
        f"optimizer_success={fit.optimizer_success}"
    )
    print(f"Figure: {fig_path.relative_to(PROJECT_ROOT)}")
    print(f"Elapsed {elapsed:.2f}s ({solver}; no placebos, no Socrata/rebuild)")

    out = PROCESSED_DIR / "regularized_synth_b60_demo.csv"
    pd.DataFrame(
        [
            {
                "treated_route": treated,
                "baseline_effect_pct": baseline_effect,
                "ridge_effect_pct": fit.pilot_effect_pct,
                "selected_lambda": penalty,
                "hard_rule_donors": len(donors),
                "effective_donors": 1 / float(fit.weights @ fit.weights),
                "max_weight": float(fit.weights.max()),
                "ridge_pre_rmspe_pct": fit.pre_rmspe_pct,
                "optimizer_success": fit.optimizer_success,
                "solver": solver,
                "elapsed_seconds": elapsed,
                "prior_lambda": prior_lambda,
                "prior_ridge_effect_pct": prior_effect,
                "figure": str(fig_path.relative_to(PROJECT_ROOT)),
            }
        ]
    ).to_csv(out, index=False)
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}")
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


# Choice 4 binds solver at call time via main()/run_choice (see _ridge_b60_action).
_B60_SOLVER: str | None = None


def _ridge_b60_action() -> int:
    return run_ridge_b60_demo(solver=_B60_SOLVER)


ACTIONS: dict[str, Callable[[], int]] = {
    "1": setup_verify,
    "2": run_part1_fast,
    "3": run_ridge_demo,
    "4": _ridge_b60_action,
    "5": run_part2_mechanism,
    "6": socrata_smoke,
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
    if choice == "7":
        print("Quit.")
        return 0
    action = ACTIONS.get(choice)
    if action is None:
        print(f"Unknown choice: {choice!r}. Enter 1–7.")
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
        if choice == "7":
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
        help="Run one menu item non-interactively (1–7), then exit",
    )
    parser.add_argument(
        "--solver",
        choices=("nnls", "slsqp"),
        default=None,
        help="Ridge solver for B60 menu item 4 (default nnls; or MTA_RIDGE_SOLVER)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Show menu, read one choice from stdin, then exit",
    )
    args = parser.parse_args(argv)

    global _B60_SOLVER
    _B60_SOLVER = args.solver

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
