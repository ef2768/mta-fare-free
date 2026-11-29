# MTA Fare-Free Bus Pilot — Empirical Parts 1–3

Course project analysis of New York City’s 2023–2024 fare-free bus pilot (routes B60, Bx18A/B, M116, Q4, and S46/S96).

This repository packages the **code, processed data, tests, and writeups** for:

1. **Part 1** — route-level speed effects via synthetic controls (standard + ridge)
2. **Part 2** — boarding-delay mechanism using APC × segment travel time
3. **Part 3** — break-even / welfare sensitivity when Part 2 prefers bounds over a point estimate

Raw open-data downloads (~1 GB) are **not** committed. Rebuild them with the panel builders if needed.

`data/processed/part2_reduced_form_panel.csv` (~109 MB) is also excluded (GitHub’s 100 MB file limit). Regenerate with `python -m analysis.build_part2_panel` then `python -m analysis.estimate_part2`. See `data/processed/README.md`.

## Main findings

- **Ridership:** MTA APC evaluation — school-month weekday ridership rose about **30%** on pilot routes vs **6%** systemwide.
- **Speed (Part 1):** Five-route average about **−0.5%** vs synthetic paid routes. **B60** slows ~**2.6–2.8%**, reverses after fares return, and is unusual in regularized placebos. Other routes are mixed.
- **Boarding seconds (Part 2):** No clear evidence that each passenger boarded faster. Per-boarding interaction ≈ **+0.61** seconds (95% CI **−0.46** to **+1.67**). Prefer bounds over a point estimate.
- **Intensity pattern (Part 2):** Busiest segments slowed less than quietest (~**4.5** s across routes; ~**3.8** s within route). Direction is stable; intervals include zero.
- **Part 3:** Reports break-even frontiers and fiscal/crowding sensitivities under Part 2’s bounds decision rather than pretending a precise boarding-time saving.

See `reports/PART1_RESULTS.md`, `reports/PART2_RESULTS.md`, and `reports/PART3_RESULTS.md`.

## Repository layout

```text
analysis/
  config.py, socrata.py
  build_panel.py              # Part 1 panel
  estimate_part1.py           # standard synthetic controls
  regularized_synth.py        # ridge SC sensitivity
  build_part2_panel.py        # APC–segment panel
  estimate_part2.py           # boarding × free interaction
  estimate_part2_intensity.py # intensity-group analysis
  estimate_part2_traffic.py   # traffic-control sensitivity
  estimate_part3.py           # welfare / break-even frontiers
data/
  processed/                  # analysis-ready outputs (committed)
  raw/                        # source cache (not committed)
reports/                      # writeups + validation JSON
tests/
```

## Requirements

Python 3.11+ recommended.

```powershell
python -m pip install -r requirements.txt
```

Optional Socrata app token (reduces rate limits when rebuilding raw downloads):

```powershell
$env:SOCRATA_APP_TOKEN = "your-token"
```

## Reproduce

Processed outputs are already in `data/processed/`. To rebuild:

```powershell
# Part 1
python -m analysis.build_panel
python -m analysis.estimate_part1
python -m analysis.regularized_synth

# Part 2
python -m analysis.build_part2_panel
python -m analysis.estimate_part2
python -m analysis.estimate_part2_intensity
python -m analysis.estimate_part2_traffic

# Part 3 (uses Part 2 decision artifacts)
python -m analysis.estimate_part3
```

Use `--refresh` on the panel builders to replace the local raw cache.

```powershell
python -m pytest -q
```

## Key outputs

| Part | File | Description |
| --- | --- | --- |
| 1 | `data/processed/route_month_period_panel.csv` | Route × month × period panel |
| 1 | `data/processed/part1_synthetic_summary.csv` | Standard SC effects |
| 1 | `data/processed/regularized_synth_comparison.csv` | Baseline vs ridge |
| 2 | `data/processed/part2_segment_boarding_panel.csv` | Segment boarding panel |
| 2 | `data/processed/part2_mechanism_estimates.csv` | Boarding interaction estimates |
| 2 | `data/processed/part2_intensity_estimates.csv` | Intensity-group results |
| 3 | `data/processed/part3_break_even_frontiers.csv` | Break-even frontiers |
| 3 | `data/processed/part3_route_thresholds.csv` | Route-level thresholds |
| — | `reports/PART*_RESULTS.md` | Readable results |

## Data notes

- Sources: official MTA datasets on [data.ny.gov](https://data.ny.gov/).
- Primary Part 1 sample: weekday peak. September 2023 is a transition month (pilot started Sept 24).
- Bx18 branches → `BX18AB`; S46/S96 → `S46_S96`.
- Public APC begins January 2024 and is an incomplete boarding index, not validated total route ridership \(Q\).
- Part 2 uses segment travel time as a proxy for boarding delay, not door-event seconds.

## Methods

Synthetic controls follow Abadie, Diamond, and Hainmueller (2010), with ridge regularization motivated by Doudchenko and Imbens (2016) and Abadie and L’Hour (2021). See `reports/METHODS_REFERENCES.md`.
