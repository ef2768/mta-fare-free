# Part 3 break-even frontiers and route sensitivity

## Decision path

Part 2 selected `prefer_bounds_over_point_estimate` and `use_bounds_and_break_even_frontiers`. Part 3 therefore uses the `bounds_and_break_even_frontiers` output path.

Point route classification is suppressed. The mechanism is partially
identified, so the core outputs are route-specific break-even frontiers,
conditional dwell-share thresholds, and fiscal tolerance curves.

## Benchmark route frontiers

Benchmark: p*/p0=1, measured time-cost change=0, lambda=0. The actual
fare is not assumed optimal. Lower mechanism thresholds and greater fiscal
tolerance are different dimensions; this table is not a route ranking.

| Route | Adjusted QF/Q0 | Required boarding gain | Minimum passenger dwell share | Max lambda at aggregate 50% dwell-share gain |
| --- | ---: | ---: | ---: | ---: |
| B60 | 1.268 | 11.9% | 73.3% | infeasible |
| Bx18A/B | 1.218 | 9.9% | 56.3% | infeasible |
| M116 | 1.216 | 9.8% | 55.8% | infeasible |
| Q4 | 1.272 | 12.0% | 75.1% | infeasible |
| S46/S96 | 1.155 | 7.2% | 43.0% | 21.7% |

The dwell-share threshold is a conditional diagnostic from the aggregate
MTA dwell/ridership calculation, not an estimate for the route. Full files
show required gain versus lambda, maximum lambda versus assumed gain, and
sensitivity to p*/p0. Crowding is in a separate frontier file.

## Integrated uncertainty and value of information

The integrated sensitivity crosses passenger dwell share, system ridership
growth, aggregate dwell growth, p*/p0, fiscal shadow cost, measured
time-cost change, and every configured crowding level. It reports the
mechanism/fiscal margin before crowding and total margin after crowding.
One-at-a-time margin ranges identify measurement priorities; they are not
sampling variances or probabilities.

- B60: largest one-at-a-time margin range is `pstar_to_actual_fare` (13.0%).
- Bx18A/B: largest one-at-a-time margin range is `pstar_to_actual_fare` (10.8%).
- M116: largest one-at-a-time margin range is `pstar_to_actual_fare` (10.8%).
- Q4: largest one-at-a-time margin range is `pstar_to_actual_fare` (13.2%).
- S46/S96: largest one-at-a-time margin range is `passenger_dependent_dwell_share` (10.1%).

## Cost and transfer treatment

Reported total cost, farebox loss per system-adjusted incremental boarding,
and cost per incremental boarding are descriptive, not per unique rider.
Daily weekday boarding increments use both the 245
calendar weekdays in 2023-09-24 through
2024-08-31 and a 260-weekday annual convention.
These are denominator sensitivities, not audited lifecycle estimates.
Farebox loss is treated as a transfer, not a real resource cost. A separate
file varies the real-resource share of reported non-farebox cost from 0%
to 100%; lambda separately values foregone revenue.

## Secondary equal-grid diagnostic

The retained exact-grid pass share is a secondary computational diagnostic
under equal weighting. It is not a probability, chance, or headline result.

## Maintained decisions and limits

- Reliability remains excluded.
- Alighting time per passenger remains unchanged by assumption.
- Crowding is a separate sensitivity frontier, not part of the primary result.
- Aggregate dwell evidence cannot identify route-specific boarding gains.
- Route APC changes are before/during comparisons adjusted for system growth.
- Sensitivity-range endpoints are assumption-driven, not identified bounds.
- The exponential-demand and local paid-time-cost approximations remain
  conditional modeling assumptions.

No unconditional route ranking is supported. The useful comparison is which
routes have lower mechanism thresholds versus which tolerate more fiscal
cost, without treating either dimension as decisive.
