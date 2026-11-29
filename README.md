# MTA Fare-Free Bus Pilot — Part 1

Empirical Part 1 of a course project on New York City’s 2023–2024 fare-free bus pilot (routes B60, Bx18A/B, M116, Q4, and S46/S96).

This repository reproduces the **route-level speed analysis**: panel construction from public MTA open data, synthetic controls against paid comparison routes, cross-validated ridge regularization, post-resumption reversal checks, and placebo diagnostics. A short ridership note based on the official MTA APC evaluation is included for context.

## Main findings (speed)

- The five-route average speed effect is about **−0.5%** relative to synthetic paid routes.
- **B60** shows a stable slowdown of about **2.6–2.8%**, reverses after fares return, and is unusual in the regularized placebo distribution (\(p \approx 0.036\)).
- Other routes are mixed: Bx18 and M116 are near zero; Q4 is negative but does not reverse cleanly; S46/S96 is unstable across specifications.

See `reports/PART1_RESULTS.md`, `reports/REGULARIZED_SYNTH_RESULTS.md`, and `reports/part 1 synethetic routes.md`.

## Repository layout

```text
analysis/
  config.py              # dates, datasets, treated routes
  socrata.py             # cached downloads from data.ny.gov
  build_panel.py         # route × month × period panel
  estimate_part1.py      # standard synthetic controls + diagnostics
  regularized_synth.py   # ridge SC with leave-one-month CV
data/
  processed/             # analysis-ready outputs (committed)
  raw/                   # source cache (not committed; rebuildable)
reports/                 # results writeups and validation JSON
tests/                   # unit tests for panel + estimation helpers
```

## Requirements

- Python 3.11+ recommended
- Dependencies in `requirements.txt`

```powershell
python -m pip install -r requirements.txt
```

Optional: set a Socrata app token to reduce rate limits when rebuilding raw downloads.

```powershell
$env:SOCRATA_APP_TOKEN = "your-token"
```

Public calls work without a token.

## Reproduce the analysis

Processed outputs are already in `data/processed/`. To rebuild from scratch:

```powershell
# 1. Download / refresh public sources and build the panel
python -m analysis.build_panel

# 2. Standard synthetic controls (top-20 donors) + placebos / leave-one-out
python -m analysis.estimate_part1

# 3. Ridge sensitivity with expanded hard-rule donors
python -m analysis.regularized_synth
```

Use `python -m analysis.build_panel --refresh` to replace the local raw cache.

Run tests:

```powershell
python -m pytest -q
```

## Key outputs

| File | Description |
| --- | --- |
| `data/processed/route_month_period_panel.csv` | Primary panel (Sept 2022–Dec 2024) |
| `data/processed/final_donor_pool.csv` | Donor eligibility and selected donors |
| `data/processed/part1_synthetic_summary.csv` | Standard SC pilot effects |
| `data/processed/regularized_synth_comparison.csv` | Baseline vs ridge effects |
| `reports/PART1_RESULTS.md` | Standard SC results writeup |
| `reports/REGULARIZED_SYNTH_RESULTS.md` | Ridge results writeup |
| `reports/PART1_RIDERSHIP_PRELIM.md` | Ridership note (MTA totals + APC check) |

## Data notes

- Sources are official MTA datasets on [data.ny.gov](https://data.ny.gov/) (bus speeds, service delivered, schedules, APC stop estimates).
- Raw downloads are **not** stored in git (~1 GB). They are recreated by `build_panel`.
- Primary sample: **weekday peak**. September 2023 is a transition month (pilot started Sept 24; exposure \(7/30\)).
- Bx18 / Bx18A / Bx18B → `BX18AB`; S46 / S96 → `S46_S96`.
- Public APC begins January 2024 and is an incomplete boarding index, not validated total route ridership \(Q\).

## Citation / course context

Course project analysis of the MTA Fare-Free Bus Pilot (Sept 24, 2023–Aug 31, 2024). Methods follow Abadie, Diamond, and Hainmueller (2010) synthetic controls, with ridge regularization motivated by Doudchenko and Imbens (2016) and Abadie and L’Hour (2021). See `reports/METHODS_REFERENCES.md`.
