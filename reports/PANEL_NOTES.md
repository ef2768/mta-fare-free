# Part 1 panel notes

## Analysis unit

The complete panel is route unit × month × day type × peak/off-peak period from
September 2022 through December 2024. The primary sample is weekday peak
service because route speed and delivered-service quantity are both observed
at that level.

The five treated route units are B60, BX18AB, M116, Q4, and S46_S96. BX18,
BX18A, and BX18B map to one stable route-family ID, but January 2023 is excluded
from estimation because both the historical route and new branches appear
during the redesign month. S46 and S96 are combined as the treated
local/limited pair. Speed is recomputed after combination as total mileage
divided by total operating time. Delivered service is recomputed as actual
trips divided by scheduled trips. Aggregate `ALL` records are excluded.

## Treatment timing

- Pre-period: September 2022 through August 2023.
- Transition: September 2023, with `treatment_share = 7/30`.
- Strict pilot months: October 2023 through August 2024.
- Post-resumption: September through December 2024.

The primary monthly specification should exclude September 2023 and use it in
a fractional-exposure sensitivity analysis.

## Ridership limitation

The APC file begins in January 2024. Its stop-level estimates do not represent
complete systemwide route ridership, and null observations mean no
APC-observed record rather than zero. The separate APC bridge therefore labels
its measure `incomplete_apc_boarding_index` and sets `measure_is_total_q` to
false. It must not be substituted for total `Q` without a defensible external
calibration.

Payment data are inventoried but not put into the panel. OMNY and MetroCard
entries cannot measure treated-route ridership while fares were not collected.
Official MTA APC-based route totals are still needed for a defensible
before/during ridership reproduction.

## Donor flag

The current donor flag is a preliminary data-availability screen. A route unit
must be untreated, non-express, and observed in at least 10 of the 12
pre-pilot weekday-peak months. Before estimation, freeze a narrower donor pool
using borough, route type, baseline speed/service, trend fit, and a documented
corridor-spillover screen. Do not select donors based on pilot-period outcomes.

## Fixed-service bridge

`actual_peak_trips`, `scheduled_peak_trips`, and `service_delivered_ratio` measure
peak-period effective service quantity `B` for the later fixed-service
adjustment. Despite the public field names, these counts are monthly trips
measured at the route's peak-load point, not unique physical buses. The
route-speed `total_operating_time` field supplies actual observed operating
hours. These are not reliability outcomes. The panel does not include wait time, headway
variability, customer journey-time performance, on-time performance, or any
reliability valuation.

The 2023 and 2024 Bus Schedules datasets are inventoried as the preferred next
source for all-day scheduled trips. Count revenue-service rows marked as trip
origins; do not count timepoint rows as separate trips.

## Next estimation step

The primary donor rules, descriptive comparisons, and route-specific synthetic
controls are now implemented in `analysis/estimate_part1.py`. Results are in
`reports/PART1_RESULTS.md`.

The next unresolved step is the fixed-service structural adjustment. Keep the
APC bridge descriptive until the total-ridership calibration problem is
resolved; do not present payment records as free-fare ridership.
