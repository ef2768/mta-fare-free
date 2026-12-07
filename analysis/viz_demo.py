"""Audience-facing EDA and result figures for live demos / slides.

Most helpers read committed `data/processed/` CSVs. The B60 ridge path
helper can optionally refit with the NNLS ridge solver for live talks.
Named `plot_*` / `save_*` helpers are intended as Colab menu hooks.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.config import (
    PILOT_END,
    PILOT_START,
    PROCESSED_DIR,
    PROJECT_ROOT,
    REPORT_DIR,
)

FIGURES_DIR = REPORT_DIR / "figures"

# Slide-friendly palette (avoid default purple / glow aesthetics).
TREATED_COLOR = "#0B3D5C"
DONOR_COLOR = "#7A8B99"
ACCENT = "#C45C26"
RIDGE_COLOR = "#2F6F4E"
MUTED = "#D9DEE3"

POLICY_LINES = {
    "pilot_start": pd.Timestamp(PILOT_START),
    "pilot_end": pd.Timestamp(PILOT_END),
}


def ensure_figures_dir(path: Path | None = None) -> Path:
    """Create the figure output directory if missing."""
    out = path or FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def _style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#1E293B",
            "text.color": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": MUTED,
            "grid.linewidth": 0.8,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path:
    dest = ensure_figures_dir(out_dir) / name
    fig.savefig(dest)
    plt.close(fig)
    return dest


def _mark_policy(ax: plt.Axes, *, ymin: float | None = None, ymax: float | None = None) -> None:
    """Shade the fare-free pilot window on a time axis."""
    y0, y1 = (ymin, ymax) if ymin is not None and ymax is not None else ax.get_ylim()
    ax.axvspan(
        POLICY_LINES["pilot_start"],
        POLICY_LINES["pilot_end"],
        color=ACCENT,
        alpha=0.12,
        zorder=0,
        label="fare-free window",
    )
    ax.set_ylim(y0, y1)


def load_route_panel(path: Path | None = None) -> pd.DataFrame:
    """Load route × month × period panel."""
    panel = pd.read_csv(path or PROCESSED_DIR / "route_month_period_panel.csv", parse_dates=["month"])
    panel["treated_route"] = panel["treated_route"].astype(bool)
    panel["primary_sample"] = panel["primary_sample"].astype(bool)
    panel["donor_eligible"] = panel["donor_eligible"].astype(bool)
    panel["analysis_excluded"] = panel["analysis_excluded"].astype(bool)
    return panel


def load_apc_bridge(path: Path | None = None) -> pd.DataFrame:
    """Load 2024 APC boarding-index bridge (not total ridership Q)."""
    apc = pd.read_csv(path or PROCESSED_DIR / "route_month_apc_bridge.csv", parse_dates=["month"])
    apc["treated_route"] = apc["treated_route"].astype(bool)
    return apc


# ---------------------------------------------------------------------------
# 1) Exploratory — raw-ish / early panel
# ---------------------------------------------------------------------------


def plot_route_month_speeds(
    panel: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Weekday-peak speeds for treated routes (real panel series)."""
    _style()
    panel = load_route_panel() if panel is None else panel
    primary = panel[panel["primary_sample"] & panel["treated_route"]].copy()
    primary = primary.sort_values(["route_unit", "month"])

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for route, grp in primary.groupby("route_unit"):
        ax.plot(grp["month"], grp["average_speed_mph"], marker="o", ms=3.5, lw=1.4, label=route)
    _mark_policy(ax)
    ax.set_title("Treated routes — weekday-peak average speed (mph)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average speed (mph)")
    ax.legend(ncol=3, frameon=True, loc="upper right")
    fig.autofmt_xdate()
    path = _save(fig, "eda_route_month_speeds.png", out_dir)
    if show:
        pass
    return path


def plot_apc_boardings_over_time(
    apc: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """APC boarding index for treated routes (weekday); coverage starts 2024-01."""
    _style()
    apc = load_apc_bridge() if apc is None else apc
    # day_type 1 = weekday in the bridge builder.
    weekday = apc[(apc["day_type"] == 1) & apc["treated_route"]].copy()
    weekday = weekday.sort_values(["route_unit", "month"])

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for route, grp in weekday.groupby("route_unit"):
        ax.plot(
            grp["month"],
            grp["apc_boarding_index"] / 1_000.0,
            marker="o",
            ms=4,
            lw=1.5,
            label=route,
        )
    ax.set_title("APC boarding index — treated routes (weekday, thousands)")
    ax.set_xlabel("Month")
    ax.set_ylabel("APC boarding index (000s)")
    ax.legend(ncol=3, frameon=True)
    ax.annotate(
        "Public APC begins Jan 2024\n(incomplete boarding index, not total Q)",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        va="top",
        fontsize=9,
        color="#475569",
    )
    fig.autofmt_xdate()
    path = _save(fig, "eda_apc_boardings_over_time.png", out_dir)
    if show:
        pass
    return path


def plot_panel_coverage_over_time(
    panel: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Count of routes with non-null weekday-peak speed each month."""
    _style()
    panel = load_route_panel() if panel is None else panel
    peak = panel[panel["day_type"].eq(1) & panel["period"].eq("Peak")].copy()
    with_speed = peak[peak["average_speed_mph"].notna()]
    treated_counts = (
        with_speed[with_speed["treated_route"]]
        .groupby("month")["route_unit"]
        .nunique()
        .rename("treated_with_speed")
    )
    counts = (
        with_speed.groupby("month")["route_unit"]
        .nunique()
        .rename("routes_with_speed")
        .reset_index()
    )
    counts = counts.merge(treated_counts, on="month", how="left")
    counts["treated_with_speed"] = counts["treated_with_speed"].fillna(0)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.fill_between(counts["month"], counts["routes_with_speed"], color=DONOR_COLOR, alpha=0.35, label="all routes")
    ax.plot(counts["month"], counts["routes_with_speed"], color=DONOR_COLOR, lw=1.8)
    ax.plot(
        counts["month"],
        counts["treated_with_speed"],
        color=TREATED_COLOR,
        lw=2.2,
        marker="o",
        ms=4,
        label="treated units (≤5)",
    )
    _mark_policy(ax)
    ax.set_title("Coverage — routes with weekday-peak speed by month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Route count")
    ax.legend(loc="lower right")
    fig.autofmt_xdate()
    path = _save(fig, "eda_panel_coverage_over_time.png", out_dir)
    if show:
        pass
    return path


def plot_speed_histogram_rawish(
    panel: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Speed distribution across all day_type × period cells (messy full panel)."""
    _style()
    panel = load_route_panel() if panel is None else panel
    speeds = panel["average_speed_mph"].dropna()

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(speeds, bins=40, color=DONOR_COLOR, edgecolor="white", alpha=0.9)
    ax.axvline(speeds.median(), color=ACCENT, lw=2, label=f"median {speeds.median():.2f} mph")
    ax.set_title("Full panel speed distribution (all day types / periods)")
    ax.set_xlabel("Average speed (mph)")
    ax.set_ylabel("Route-month-period cells")
    ax.legend()
    path = _save(fig, "eda_speed_histogram_full_panel.png", out_dir)
    if show:
        pass
    return path


def plot_prelim_data_histograms(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Preliminary data distributions: speed and boarding intensity."""
    _style()
    panel = load_route_panel()
    speeds = panel["average_speed_mph"].dropna()
    part2 = pd.read_csv(
        PROCESSED_DIR / "part2_segment_boarding_panel.csv",
        usecols=["boardings_per_trip", "primary_sample", "treated_route"],
    )
    primary = part2[part2["primary_sample"].astype(bool)].copy()
    boardings = primary["boardings_per_trip"].clip(upper=100)
    treated_boardings = primary.loc[primary["treated_route"].astype(bool), "boardings_per_trip"].clip(upper=100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].hist(speeds, bins=35, color=DONOR_COLOR, edgecolor="white", alpha=0.9)
    axes[0].axvline(speeds.median(), color=ACCENT, lw=2, label=f"median {speeds.median():.2f} mph")
    axes[0].set_title("Speed distribution (full route-month-period panel)")
    axes[0].set_xlabel("Average speed (mph)")
    axes[0].set_ylabel("Cells")
    axes[0].legend()

    axes[1].hist(boardings, bins=45, color=TREATED_COLOR, edgecolor="white", alpha=0.85)
    axes[1].axvline(
        boardings.median(),
        color=DONOR_COLOR,
        lw=2,
        ls="--",
        label=f"all primary median {boardings.median():.1f}",
    )
    axes[1].axvline(
        treated_boardings.median(),
        color=ACCENT,
        lw=2,
        label=f"treated median {treated_boardings.median():.1f}",
    )
    axes[1].set_title("Boarding intensity (Part 2 primary sample, clipped at 100)")
    axes[1].set_xlabel("Boardings per trip")
    axes[1].set_ylabel("Segment-hour cells")
    axes[1].legend()

    fig.suptitle("Preliminary data distributions", y=1.02, fontsize=13)
    fig.tight_layout()
    path = _save(fig, "prelim_data_histograms.png", out_dir)
    if show:
        pass
    return path


# ---------------------------------------------------------------------------
# 2) Cleaning story — filters / aggregation as visuals
# ---------------------------------------------------------------------------


def plot_sample_funnel(
    panel: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Row counts through Part 1 primary-sample filters."""
    _style()
    panel = load_route_panel() if panel is None else panel
    stages = [
        ("All cells", len(panel)),
        ("Weekday", int(panel["day_type"].eq(1).sum())),
        ("Weekday + Peak", int((panel["day_type"].eq(1) & panel["period"].eq("Peak")).sum())),
        (
            "Primary sample\n(excl. redesign month)",
            int(panel["primary_sample"].sum()),
        ),
        (
            "Primary + treated",
            int((panel["primary_sample"] & panel["treated_route"]).sum()),
        ),
    ]
    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(stages))[::-1]
    colors = [DONOR_COLOR, DONOR_COLOR, DONOR_COLOR, TREATED_COLOR, ACCENT]
    bars = ax.barh(y, values, color=colors, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Rows")
    ax.set_title("Part 1 panel → primary sample (row funnel)")
    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.18)
    path = _save(fig, "clean_sample_funnel.png", out_dir)
    if show:
        pass
    return path


def plot_primary_vs_full_speed(
    panel: pd.DataFrame | None = None,
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Before/after: full-panel vs weekday-peak primary speed distributions."""
    _style()
    panel = load_route_panel() if panel is None else panel
    full = panel["average_speed_mph"].dropna()
    primary = panel.loc[panel["primary_sample"], "average_speed_mph"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(full, bins=35, density=True, alpha=0.45, color=DONOR_COLOR, label=f"full panel (n={len(full):,})")
    ax.hist(
        primary,
        bins=35,
        density=True,
        alpha=0.55,
        color=TREATED_COLOR,
        label=f"primary weekday-peak (n={len(primary):,})",
    )
    ax.set_title("Cleaning step — speed density before vs after primary filter")
    ax.set_xlabel("Average speed (mph)")
    ax.set_ylabel("Density")
    ax.legend()
    path = _save(fig, "clean_primary_vs_full_speed.png", out_dir)
    if show:
        pass
    return path


def plot_donor_pool_screen(
    treated: str = "B60",
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Donor screening for one treated route: hard rules → selected final."""
    _style()
    donors = pd.read_csv(PROCESSED_DIR / "final_donor_pool.csv")
    subset = donors[donors["treated_route"] == treated].copy()
    if subset.empty:
        raise ValueError(f"No donor-pool rows for treated={treated}")

    stages = [
        ("Candidate rows", len(subset)),
        ("Same borough", int(subset["same_borough"].sum())),
        ("Hard rules pass", int(subset["passes_hard_rules"].sum())),
        ("Selected final (≤20)", int(subset["selected_final"].sum())),
    ]
    labels = [s[0] for s in stages]
    values = np.array([s[1] for s in stages], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.1, 1.2]})

    y = np.arange(len(stages))[::-1]
    axes[0].barh(y, values, color=[DONOR_COLOR, DONOR_COLOR, TREATED_COLOR, ACCENT])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Donor routes")
    axes[0].set_title(f"{treated} — donor pool funnel")
    for yi, val in zip(y, values):
        axes[0].text(val + 0.5, yi, f"{int(val)}", va="center")

    selected = subset[subset["selected_final"]].sort_values("pre_distance")
    axes[1].barh(
        selected["donor_route"][::-1],
        selected["pre_distance"][::-1],
        color=TREATED_COLOR,
    )
    axes[1].set_xlabel("Pre-pilot feature distance")
    axes[1].set_title(f"{treated} — selected donors")
    fig.tight_layout()
    path = _save(fig, f"clean_donor_pool_{treated.lower()}.png", out_dir)
    if show:
        pass
    return path


def plot_treated_vs_donor_speed_paths(
    treated: str = "B60",
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Treated primary speed vs light donor-cloud (selected final donors)."""
    _style()
    panel = load_route_panel()
    donors = pd.read_csv(PROCESSED_DIR / "final_donor_pool.csv")
    selected = donors.loc[
        (donors["treated_route"] == treated) & donors["selected_final"], "donor_route"
    ].tolist()
    primary = panel[panel["primary_sample"]].copy()

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for route in selected:
        series = primary[primary["route_unit"] == route].sort_values("month")
        ax.plot(series["month"], series["average_speed_mph"], color=MUTED, lw=1.0, alpha=0.9)
    treated_series = primary[primary["route_unit"] == treated].sort_values("month")
    ax.plot(
        treated_series["month"],
        treated_series["average_speed_mph"],
        color=TREATED_COLOR,
        lw=2.4,
        marker="o",
        ms=3.5,
        label=treated,
    )
    # Legend proxy for donors
    ax.plot([], [], color=DONOR_COLOR, lw=1.5, label=f"selected donors (n={len(selected)})")
    _mark_policy(ax)
    ax.set_title(f"{treated} vs selected paid donors — weekday-peak speed")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average speed (mph)")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    path = _save(fig, f"clean_treated_vs_donors_{treated.lower()}.png", out_dir)
    if show:
        pass
    return path


# ---------------------------------------------------------------------------
# 3) Analysis intuition — Part 1 SC / ridge, Part 2 FE / intensity
# ---------------------------------------------------------------------------


def plot_part1_sc_paths(
    treated: str = "B60",
    outcome: str = "average_speed_mph",
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Actual vs synthetic control path for one treated route."""
    _style()
    monthly = pd.read_csv(PROCESSED_DIR / "part1_synthetic_monthly.csv", parse_dates=["month"])
    summary = pd.read_csv(PROCESSED_DIR / "part1_synthetic_summary.csv")
    series = monthly[(monthly["treated_route"] == treated) & (monthly["outcome"] == outcome)].sort_values(
        "month"
    )
    if series.empty:
        raise ValueError(f"No SC monthly rows for {treated} / {outcome}")
    effect = summary.loc[
        (summary["treated_route"] == treated) & (summary["outcome"] == outcome), "pilot_effect_pct"
    ]
    effect_str = f"{float(effect.iloc[0]):+.2f}%" if not effect.empty else "n/a"

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(series["month"], series["actual"], color=TREATED_COLOR, lw=2.2, label=f"{treated} actual")
    ax.plot(
        series["month"],
        series["synthetic"],
        color=ACCENT,
        lw=2.0,
        ls="--",
        label="synthetic control",
    )
    _mark_policy(ax)
    ax.set_title(f"Part 1 SC — {treated} speed (pilot effect {effect_str})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average speed (mph)")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    path = _save(fig, f"part1_sc_paths_{treated.lower()}.png", out_dir)
    if show:
        pass
    return path


def _b60_ridge_monthly_live() -> tuple[pd.DataFrame, float, float]:
    """Live NNLS ridge CV + refit for B60 (processed panels only)."""
    from analysis.estimate_part1 import PRE_END, PRE_START, load_primary_panel
    from analysis.regularized_synth import fit_ridge, leave_one_month_out_cv

    treated = "B60"
    primary = load_primary_panel(PROCESSED_DIR / "route_month_period_panel.csv")
    donor_pool = pd.read_csv(PROCESSED_DIR / "final_donor_pool.csv")
    donors = donor_pool.loc[
        donor_pool["treated_route"].eq(treated) & donor_pool["passes_hard_rules"],
        "donor_route",
    ].tolist()
    values = primary.pivot(
        index="month", columns="route_unit", values="average_speed_mph"
    )[[treated, *donors]].sort_index()
    pre = values.index.to_series().between(PRE_START, PRE_END) & values[treated].notna()
    y_pre = values.loc[pre, treated].to_numpy(dtype=float)
    x_pre = values.loc[pre, donors].to_numpy(dtype=float)
    penalty, _scores = leave_one_month_out_cv(y_pre, x_pre, method="nnls")
    fit = fit_ridge(primary, treated, donors, penalty, method="nnls")
    return fit.monthly.copy(), float(penalty), float(fit.pilot_effect_pct)


def plot_part1_ridge_sc_paths_b60(
    *,
    live: bool = True,
    monthly: pd.DataFrame | None = None,
    penalty: float | None = None,
    effect: float | None = None,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """B60 actual vs NNLS ridge synthetic — Part 1 treated-vs-synthetic figure.

    Default ``live=True`` refits with the professor NNLS ridge solver on the
    committed panel + donor pool (no raw rebuild). Pass ``monthly`` / ``penalty``
    / ``effect`` to reuse a fit already computed by the demo menu. Set
    ``live=False`` (and omit monthly) to plot committed
    ``regularized_synth_monthly.csv`` for B60 only.
    """
    _style()
    treated = "B60"
    synth_col = "synthetic_regularized"
    if monthly is not None:
        series = monthly.sort_values("month")
        if penalty is None or effect is None:
            raise ValueError("penalty and effect are required when monthly is provided")
    elif live:
        series, penalty, effect = _b60_ridge_monthly_live()
        series = series.sort_values("month")
    else:
        stored = pd.read_csv(
            PROCESSED_DIR / "regularized_synth_monthly.csv", parse_dates=["month"]
        )
        series = stored[stored["treated_route"].eq(treated)].sort_values("month")
        if series.empty:
            raise ValueError("No ridge monthly rows for B60")
        cmp = pd.read_csv(PROCESSED_DIR / "regularized_synth_comparison.csv")
        row = cmp.loc[cmp["treated_route"].eq(treated)].iloc[0]
        penalty = float(row["selected_lambda"])
        effect = float(row["ridge_effect_pct"])

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(
        series["month"],
        series["actual"],
        color=TREATED_COLOR,
        lw=2.2,
        label=f"{treated} actual",
    )
    ax.plot(
        series["month"],
        series[synth_col],
        color=RIDGE_COLOR,
        lw=2.0,
        ls="--",
        label="ridge synthetic (NNLS)",
    )
    _mark_policy(ax)
    ax.set_title(
        f"Part 1 ridge SC — {treated} "
        f"(ν={penalty:g}, pilot effect {effect:+.2f}%)"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Average speed (mph)")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    path = _save(fig, "part1_ridge_sc_paths_b60.png", out_dir)
    if show:
        pass
    return path


def plot_part1_sc_paths_all_routes(
    outcome: str = "average_speed_mph",
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Multi-panel actual vs synthetic paths for all treated routes in Part 1."""
    _style()
    monthly = pd.read_csv(PROCESSED_DIR / "part1_synthetic_monthly.csv", parse_dates=["month"])
    summary = pd.read_csv(PROCESSED_DIR / "part1_synthetic_summary.csv")
    speed = monthly[monthly["outcome"] == outcome].copy()
    routes = ["B60", "BX18AB", "M116", "Q4", "S46_S96"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharex=True)
    axes_flat = list(axes.ravel())
    for ax, route in zip(axes_flat, routes):
        series = speed[speed["treated_route"] == route].sort_values("month")
        if series.empty:
            continue
        effect = summary.loc[
            (summary["treated_route"] == route) & (summary["outcome"] == outcome),
            "pilot_effect_pct",
        ]
        effect_str = f"{float(effect.iloc[0]):+.2f}%" if not effect.empty else "n/a"

        ax.plot(series["month"], series["actual"], color=TREATED_COLOR, lw=2.0, label="actual")
        ax.plot(series["month"], series["synthetic"], color=ACCENT, lw=1.8, ls="--", label="synthetic")
        _mark_policy(ax)
        ax.set_title(f"{route} ({effect_str})", fontsize=11)
        ax.tick_params(axis="x", rotation=28)

    axes_flat[-1].axis("off")
    # One shared legend for cleaner slide display.
    legend_handles = [
        plt.Line2D([0], [0], color=TREATED_COLOR, lw=2.0, label="actual"),
        plt.Line2D([0], [0], color=ACCENT, lw=1.8, ls="--", label="synthetic"),
        plt.Rectangle((0, 0), 1, 1, fc=ACCENT, alpha=0.12, label="fare-free window"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Part 1 SC paths — treated routes vs synthetic controls (weekday-peak speed)", y=0.98)
    fig.text(0.5, 0.04, "Month", ha="center")
    fig.text(0.02, 0.5, "Average speed (mph)", va="center", rotation="vertical")
    fig.tight_layout(rect=[0.03, 0.07, 0.98, 0.94])
    path = _save(fig, "part1_sc_paths_all_routes.png", out_dir)
    if show:
        pass
    return path


def plot_part1_sc_effects(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Pilot speed effects (%) for five treated routes (matches summary CSV)."""
    _style()
    summary = pd.read_csv(PROCESSED_DIR / "part1_synthetic_summary.csv")
    speed = summary[summary["outcome"] == "average_speed_mph"].copy()
    order = ["B60", "BX18AB", "M116", "Q4", "S46_S96"]
    speed["treated_route"] = pd.Categorical(speed["treated_route"], categories=order, ordered=True)
    speed = speed.sort_values("treated_route")
    mean_effect = speed["pilot_effect_pct"].mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [ACCENT if v < 0 else TREATED_COLOR for v in speed["pilot_effect_pct"]]
    ax.bar(speed["treated_route"].astype(str), speed["pilot_effect_pct"], color=colors, edgecolor="white")
    ax.axhline(0, color="#334155", lw=1)
    ax.axhline(mean_effect, color=DONOR_COLOR, ls="--", lw=1.5, label=f"equal-weight mean {mean_effect:+.2f}%")
    ax.set_ylabel("Pilot effect (% vs synthetic)")
    ax.set_title("Part 1 — synthetic-control speed effects")
    for x, y, p in zip(speed["treated_route"].astype(str), speed["pilot_effect_pct"], speed["placebo_pvalue"]):
        ax.text(x, y + (0.15 if y >= 0 else -0.25), f"{y:+.2f}%\np={p:.3f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=9)
    ax.legend(loc="lower right")
    path = _save(fig, "part1_sc_effects.png", out_dir)
    if show:
        pass
    return path


def plot_part1_ridge_vs_baseline(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Baseline SC vs ridge-regularized speed effects."""
    _style()
    cmp = pd.read_csv(PROCESSED_DIR / "regularized_synth_comparison.csv")
    order = ["B60", "BX18AB", "M116", "Q4", "S46_S96"]
    cmp["treated_route"] = pd.Categorical(cmp["treated_route"], categories=order, ordered=True)
    cmp = cmp.sort_values("treated_route")

    x = np.arange(len(cmp))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, cmp["baseline_effect_pct"], width, color=TREATED_COLOR, label="baseline SC")
    ax.bar(x + width / 2, cmp["ridge_effect_pct"], width, color=RIDGE_COLOR, label="ridge SC")
    ax.axhline(0, color="#334155", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(cmp["treated_route"].astype(str))
    ax.set_ylabel("Pilot effect (%)")
    ax.set_title("Part 1 — baseline vs ridge synthetic control")
    for i, row in enumerate(cmp.itertuples()):
        ax.text(i + width / 2, row.ridge_effect_pct, f"ν={row.selected_lambda:g}", ha="center", va="bottom" if row.ridge_effect_pct >= 0 else "top", fontsize=8, color=RIDGE_COLOR)
    ax.legend()
    path = _save(fig, "part1_ridge_vs_baseline.png", out_dir)
    if show:
        pass
    return path


def plot_part1_sc_gaps_small_multiples(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Gap (% actual − synthetic) for all five treated routes."""
    _style()
    monthly = pd.read_csv(PROCESSED_DIR / "part1_synthetic_monthly.csv", parse_dates=["month"])
    speed = monthly[monthly["outcome"] == "average_speed_mph"].copy()
    routes = ["B60", "BX18AB", "M116", "Q4", "S46_S96"]

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
    axes_flat = list(axes.ravel())
    for ax, route in zip(axes_flat, routes):
        series = speed[speed["treated_route"] == route].sort_values("month")
        ax.axhline(0, color="#94A3B8", lw=1)
        ax.fill_between(
            series["month"],
            0,
            series["gap_pct"],
            where=series["gap_pct"] >= 0,
            color=TREATED_COLOR,
            alpha=0.35,
            interpolate=True,
        )
        ax.fill_between(
            series["month"],
            0,
            series["gap_pct"],
            where=series["gap_pct"] < 0,
            color=ACCENT,
            alpha=0.35,
            interpolate=True,
        )
        ax.plot(series["month"], series["gap_pct"], color="#1E293B", lw=1.2)
        _mark_policy(ax)
        ax.set_title(route, fontsize=11)
    axes_flat[-1].axis("off")
    fig.suptitle("Part 1 — monthly gap vs synthetic (%), weekday-peak speed", y=1.01)
    for ax in axes[1, :]:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    path = _save(fig, "part1_sc_gaps_small_multiples.png", out_dir)
    if show:
        pass
    return path


def _draw_ci_whiskers(
    ax: plt.Axes,
    *,
    y: np.ndarray | list[float],
    point: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    high: pd.Series | np.ndarray,
    color: str = TREATED_COLOR,
    whisker_color: str | None = None,
    point_size: float = 55,
) -> None:
    """Horizontal point + 95% CI whiskers (forest-plot style)."""
    whisker_color = whisker_color or DONOR_COLOR
    y_arr = np.asarray(y, dtype=float)
    point_arr = np.asarray(point, dtype=float)
    low_arr = np.asarray(low, dtype=float)
    high_arr = np.asarray(high, dtype=float)
    ax.hlines(y_arr, low_arr, high_arr, color=whisker_color, lw=2.2, zorder=2)
    # End caps
    cap = 0.18
    for yi, lo, hi in zip(y_arr, low_arr, high_arr):
        ax.vlines(lo, yi - cap, yi + cap, color=whisker_color, lw=2.0, zorder=2)
        ax.vlines(hi, yi - cap, yi + cap, color=whisker_color, lw=2.0, zorder=2)
    ax.scatter(point_arr, y_arr, s=point_size, color=color, zorder=3, edgecolors="white", linewidths=0.6)


def plot_part2_mechanism_interaction(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """β̂₃ (free × boardings/trip) in seconds for primary + key specs."""
    _style()
    est = pd.read_csv(PROCESSED_DIR / "part2_mechanism_estimates.csv")
    keep = [
        "primary_peak_denominator_compatible_bpt",
        "am_peak_bpt",
        "pm_peak_bpt",
        "peak_without_BX18AB_bpt",
        "peak_min_10_trips_bpt",
    ]
    labels = {
        "primary_peak_denominator_compatible_bpt": "Primary",
        "am_peak_bpt": "AM peak",
        "pm_peak_bpt": "PM peak",
        "peak_without_BX18AB_bpt": "Excl. Bx18",
        "peak_min_10_trips_bpt": "Min 10 trips",
    }
    sub = est[est["specification"].isin(keep)].copy()
    sub["label"] = sub["specification"].map(labels)
    sub["seconds"] = sub["beta_free_x_boardings"] * 60.0
    sub["ci_low_s"] = sub["ci95_low"] * 60.0
    sub["ci_high_s"] = sub["ci95_high"] * 60.0
    sub["label"] = pd.Categorical(sub["label"], categories=[labels[k] for k in keep], ordered=True)
    sub = sub.sort_values("label")

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(sub))
    ax.axvline(0, color="#94A3B8", lw=1.2, zorder=1)
    # Shade intervals that cross zero (uncertainty includes "no effect").
    for yi, lo, hi in zip(y, sub["ci_low_s"], sub["ci_high_s"]):
        if lo <= 0 <= hi:
            ax.axhspan(yi - 0.35, yi + 0.35, color=MUTED, alpha=0.55, zorder=0)
    _draw_ci_whiskers(
        ax,
        y=y,
        point=sub["seconds"],
        low=sub["ci_low_s"],
        high=sub["ci_high_s"],
    )
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].astype(str))
    ax.set_xlabel("Seconds per boarding (β̂₃ × 60), 95% CI whiskers")
    ax.set_title("Part 2 — free × boardings/trip interaction")
    primary = sub[sub["label"] == "Primary"].iloc[0]
    ax.text(
        0.98,
        0.05,
        f"Primary {primary['seconds']:+.2f} s  |  95% CI [{primary['ci_low_s']:+.2f}, {primary['ci_high_s']:+.2f}]",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#475569",
    )
    path = _save(fig, "part2_mechanism_interaction.png", out_dir)
    if show:
        pass
    return path


def plot_part2_ci_whiskers(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Boarding-interaction forest plot: main β̂₃ + leave-one-route-out checks.

    Single panel. Main estimate is visually primary; LOO rows are quieter
    robustness checks. Labels use short multi-word wording (no Primary / LOO jargon).
    """
    _style()
    mech = pd.read_csv(PROCESSED_DIR / "part2_mechanism_estimates.csv")
    loo = pd.read_csv(PROCESSED_DIR / "part2_leave_one_route_out.csv")

    primary = mech[mech["specification"] == "primary_peak_denominator_compatible_bpt"].iloc[0]
    primary_point = float(primary["beta_free_x_boardings"] * 60.0)
    primary_lo = float(primary["ci95_low"] * 60.0)
    primary_hi = float(primary["ci95_high"] * 60.0)

    loo = loo.copy()
    loo["label"] = loo["specification"].str.replace("loo_without_", "Drop route ", regex=False)
    loo["seconds"] = loo["beta_free_x_boardings"] * 60.0
    loo["ci_low_s"] = loo["ci95_low"] * 60.0
    loo["ci_high_s"] = loo["ci95_high"] * 60.0

    rows = [("Main estimate (all routes)", primary_point, primary_lo, primary_hi)]
    for row in loo.itertuples():
        rows.append((row.label, row.seconds, row.ci_low_s, row.ci_high_s))
    labels = [r[0] for r in rows]
    points = np.array([r[1] for r in rows])
    lows = np.array([r[2] for r in rows])
    highs = np.array([r[3] for r in rows])
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.axvline(0, color="#94A3B8", lw=1.3, zorder=1)
    # Orange band = main 95% CI for comparison across rows.
    ax.axvspan(primary_lo, primary_hi, color=ACCENT, alpha=0.14, zorder=0, label="Main 95% CI")

    # LOO first (lighter / smaller), then main on top as the hero row.
    for yi, pt, lo, hi, label in zip(y, points, lows, highs, labels):
        is_main = label.startswith("Main estimate")
        if is_main:
            _draw_ci_whiskers(
                ax,
                y=[yi],
                point=[pt],
                low=[lo],
                high=[hi],
                color=ACCENT,
                whisker_color=ACCENT,
                point_size=120,
            )
        else:
            # Quieter supplemental checks: thinner muted whiskers + smaller points.
            ax.hlines(yi, lo, hi, color="#B0B8C1", lw=1.4, zorder=2, alpha=0.85)
            cap = 0.12
            ax.vlines(lo, yi - cap, yi + cap, color="#B0B8C1", lw=1.3, zorder=2, alpha=0.85)
            ax.vlines(hi, yi - cap, yi + cap, color="#B0B8C1", lw=1.3, zorder=2, alpha=0.85)
            ax.scatter(
                [pt],
                [yi],
                s=28,
                color="#9AA5B1",
                zorder=3,
                edgecolors="white",
                linewidths=0.4,
                alpha=0.95,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    tick_labels = ax.get_yticklabels()
    for tick, label in zip(tick_labels, labels):
        if label.startswith("Main estimate"):
            tick.set_fontsize(12)
            tick.set_fontweight("bold")
            tick.set_color("#1E293B")
        else:
            tick.set_fontsize(9)
            tick.set_color("#94A3B8")
    ax.set_xlabel("Seconds per boarding")
    ax.set_title("Analysis 1 — boarding interaction (prefer the interval)", fontsize=13)
    ax.legend(loc="lower right", fontsize=8)
    ax.text(
        0.02,
        0.98,
        f"Main {primary_point:+.2f}s\n[{primary_lo:+.2f}, {primary_hi:+.2f}]",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        fontweight="bold",
        color=ACCENT,
    )
    fig.tight_layout()
    path = _save(fig, "part2_ci_whiskers.png", out_dir)
    if show:
        pass
    return path


def plot_part2_intensity_quartiles(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Primary intensity quartile free effects + Q4−Q1 gap (seconds), CI whiskers."""
    _style()
    est = pd.read_csv(PROCESSED_DIR / "part2_intensity_estimates.csv")
    primary = est[(est["specification"] == "primary") & (est["model"] == "quartiles_pooled_quartile")].copy()
    order = ["free_effect_q1", "free_effect_q2", "free_effect_q3", "free_effect_q4", "q4_minus_q1"]
    labels = {
        "free_effect_q1": "Q1\nquietest",
        "free_effect_q2": "Q2",
        "free_effect_q3": "Q3",
        "free_effect_q4": "Q4\nbusiest",
        "q4_minus_q1": "Q4 − Q1",
    }
    primary["estimand"] = pd.Categorical(primary["estimand"], categories=order, ordered=True)
    primary = primary.sort_values("estimand")
    primary["seconds"] = primary["estimate"] * 60.0
    primary["ci_low_s"] = primary["ci95_low"] * 60.0
    primary["ci_high_s"] = primary["ci95_high"] * 60.0

    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(primary))
    colors = [TREATED_COLOR] * 4 + [ACCENT]
    ax.axhline(0, color="#94A3B8", lw=1.2, zorder=1)
    # Vertical whiskers (point + CI) instead of bar+error so the range dominates.
    for xi, row, col in zip(x, primary.itertuples(), colors):
        ax.vlines(xi, row.ci_low_s, row.ci_high_s, color=DONOR_COLOR, lw=2.2, zorder=2)
        ax.hlines(row.ci_low_s, xi - 0.12, xi + 0.12, color=DONOR_COLOR, lw=2.0, zorder=2)
        ax.hlines(row.ci_high_s, xi - 0.12, xi + 0.12, color=DONOR_COLOR, lw=2.0, zorder=2)
        ax.scatter([xi], [row.seconds], s=70, color=col, zorder=3, edgecolors="white", linewidths=0.6)
        if row.ci_low_s <= 0 <= row.ci_high_s:
            ax.axvspan(xi - 0.35, xi + 0.35, color=MUTED, alpha=0.45, zorder=0)
        ax.text(xi, row.ci_high_s + 0.8, f"{row.seconds:+.1f}s", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[e] for e in primary["estimand"].astype(str)])
    ax.set_ylabel("Free-fare effect on segment travel time (seconds)")
    ax.set_title("Part 2 — intensity quartiles with 95% CI whiskers")
    path = _save(fig, "part2_intensity_quartiles.png", out_dir)
    if show:
        pass
    return path


def plot_part2_boarding_intensity_hist(
    *,
    out_dir: Path | None = None,
    show: bool = False,
) -> Path:
    """Boardings-per-trip distribution on the Part 2 primary sample (messy exposure)."""
    _style()
    panel = pd.read_csv(PROCESSED_DIR / "part2_segment_boarding_panel.csv", usecols=["boardings_per_trip", "primary_sample", "treated_route"])
    primary = panel[panel["primary_sample"].astype(bool)].copy()
    # Cap display at 100 to match estimation screen; keep truthfulness about mass below.
    clipped = primary["boardings_per_trip"].clip(upper=100)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(clipped, bins=50, color=DONOR_COLOR, edgecolor="white", alpha=0.9)
    treated = primary.loc[primary["treated_route"].astype(bool), "boardings_per_trip"].clip(upper=100)
    ax.axvline(treated.median(), color=ACCENT, lw=2, label=f"treated median {treated.median():.1f} bpt")
    ax.axvline(clipped.median(), color=TREATED_COLOR, lw=2, ls="--", label=f"all primary median {clipped.median():.1f} bpt")
    ax.set_title("Part 2 exposure — boardings per trip (primary sample, clipped at 100)")
    ax.set_xlabel("Boardings per trip")
    ax.set_ylabel("Segment-hour cells")
    ax.legend()
    path = _save(fig, "part2_boarding_intensity_hist.png", out_dir)
    if show:
        pass
    return path


# ---------------------------------------------------------------------------
# Batch runners / Colab hooks
# ---------------------------------------------------------------------------

DEMO_FIGURE_HOOKS: dict[str, Callable[..., Path]] = {
    "plot_route_month_speeds": plot_route_month_speeds,
    "plot_apc_boardings_over_time": plot_apc_boardings_over_time,
    "plot_panel_coverage_over_time": plot_panel_coverage_over_time,
    "plot_speed_histogram_rawish": plot_speed_histogram_rawish,
    "plot_sample_funnel": plot_sample_funnel,
    "plot_primary_vs_full_speed": plot_primary_vs_full_speed,
    "plot_donor_pool_screen": plot_donor_pool_screen,
    "plot_treated_vs_donor_speed_paths": plot_treated_vs_donor_speed_paths,
    "plot_part1_sc_paths": plot_part1_sc_paths,
    "plot_part1_ridge_sc_paths_b60": plot_part1_ridge_sc_paths_b60,
    "plot_part1_sc_paths_all_routes": plot_part1_sc_paths_all_routes,
    "plot_part1_sc_effects": plot_part1_sc_effects,
    "plot_part1_ridge_vs_baseline": plot_part1_ridge_vs_baseline,
    "plot_part1_sc_gaps_small_multiples": plot_part1_sc_gaps_small_multiples,
    "plot_part2_mechanism_interaction": plot_part2_mechanism_interaction,
    "plot_part2_ci_whiskers": plot_part2_ci_whiskers,
    "plot_part2_intensity_quartiles": plot_part2_intensity_quartiles,
    "plot_part2_boarding_intensity_hist": plot_part2_boarding_intensity_hist,
    "plot_prelim_data_histograms": plot_prelim_data_histograms,
}

# Presentation order: Part 1 treated-vs-synthetic is B60 NNLS ridge (not five-route classical SC).
RECOMMENDED_DEMO_SEQUENCE: list[tuple[str, Callable[..., Path], dict]] = [
    ("clean_primary_vs_full_speed.png", plot_primary_vs_full_speed, {}),
    ("clean_sample_funnel.png", plot_sample_funnel, {}),
    ("clean_treated_vs_donors_b60.png", plot_treated_vs_donor_speed_paths, {"treated": "B60"}),
    ("part1_ridge_sc_paths_b60.png", plot_part1_ridge_sc_paths_b60, {"live": True}),
    ("part2_intensity_quartiles.png", plot_part2_intensity_quartiles, {}),
    ("prelim_data_histograms.png", plot_prelim_data_histograms, {}),
]


def list_demo_hooks() -> list[str]:
    """Colab-callable hooks in final recommended demo sequence order."""
    return [fn.__name__ for _, fn, _ in RECOMMENDED_DEMO_SEQUENCE]


def list_all_hooks() -> list[str]:
    """All available plotting helpers, including non-demo utilities."""
    return list(DEMO_FIGURE_HOOKS.keys())


def save_all_demo_figures(*, out_dir: Path | None = None) -> list[Path]:
    """Generate only the final recommended demo figure sequence."""
    ensure_figures_dir(out_dir)
    paths: list[Path] = []
    for _, fn, kwargs in RECOMMENDED_DEMO_SEQUENCE:
        paths.append(fn(out_dir=out_dir, **kwargs))
    return paths


def copy_figures_to(
    dest: Path,
    *,
    names: Iterable[str] | None = None,
    source_dir: Path | None = None,
) -> list[Path]:
    """Copy selected (or all) PNGs to another directory (e.g. Project media/eda)."""
    source = ensure_figures_dir(source_dir)
    dest.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    files = list(source.glob("*.png")) if names is None else [source / n for n in names]
    for src in files:
        if not src.exists():
            continue
        target = dest / src.name
        shutil.copy2(src, target)
        copied.append(target)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audience EDA / result demo figures")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory for PNG outputs (default: reports/figures)",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="Optional extra directory to copy PNGs into",
    )
    parser.add_argument("--list-hooks", action="store_true", help="Print Colab-callable hook names")
    args = parser.parse_args()

    if args.list_hooks:
        for name in list_demo_hooks():
            print(name)
        return

    paths = save_all_demo_figures(out_dir=args.out_dir)
    print(f"wrote {len(paths)} figures to {args.out_dir}")
    for path in paths:
        print(f"  {path.relative_to(PROJECT_ROOT)}")
    if args.copy_to is not None:
        copied = copy_figures_to(
            args.copy_to,
            source_dir=args.out_dir,
            names=[path.name for path in paths],
        )
        print(f"copied {len(copied)} figures to {args.copy_to}")


if __name__ == "__main__":
    main()
