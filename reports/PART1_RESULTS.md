# Part 1 preliminary results

These are observational synthetic-control estimates, not randomized effects.
The primary sample is weekday peak service; September 2023 is excluded.

## Donor specification

- Untreated, non-express routes with complete analysis-window data.
- Same borough as the treated route.
- Historical stop overlap screen using the September 6, 2023 schedule.
- Up to 20 nearest routes selected using pre-pilot speed and service features.
- Synthetic weights are nonnegative and sum to one.

## Speed estimates

- B60: pilot effect -2.78%; pre-fit RMSPE 0.42% of baseline; placebo p=0.050; leave-one-donor range -2.87% to -2.63%; post-resumption effect +0.39%; pre-period fake-policy effect +0.55%; 20 candidate donors.
- BX18AB: pilot effect +0.38%; pre-fit RMSPE 1.04% of baseline; placebo p=0.632; leave-one-donor range +0.13% to +0.60%; post-resumption effect +0.06%; pre-period fake-policy effect -0.37%; 20 candidate donors.
- M116: pilot effect +0.97%; pre-fit RMSPE 0.62% of baseline; placebo p=0.476; leave-one-donor range +0.38% to +1.04%; post-resumption effect +2.47%; pre-period fake-policy effect +0.79%; 20 candidate donors.
- Q4: pilot effect -1.78%; pre-fit RMSPE 0.91% of baseline; placebo p=0.400; leave-one-donor range -3.95% to -1.53%; post-resumption effect -2.59%; pre-period fake-policy effect -0.68%; 20 candidate donors.
- S46_S96: pilot effect +0.84%; pre-fit RMSPE 0.74% of baseline; placebo p=0.526; leave-one-donor range -1.49% to +1.54%; post-resumption effect +2.97%; pre-period fake-policy effect +1.62%; 20 candidate donors.

Equal-weight mean across the five routes: -0.47%.

A negative speed effect means the treated route was slower than its
synthetic paid-fare comparison during the pilot.

Only B60 combines a clear negative estimate, a stable donor sensitivity
range, a near-minimum placebo p-value, and reversal after fares resumed.
Q4 remains negative under donor deletion but does not reverse after the
pilot and is not unusual relative to its route placebos.

## Actual peak-trip estimates

- B60: +0.94% relative to synthetic; pre-fit RMSPE 0.85% (usable pre-fit).
- BX18AB: +26.93% relative to synthetic; pre-fit RMSPE 29.87% (poor pre-fit; do not interpret).
- M116: -5.89% relative to synthetic; pre-fit RMSPE 0.85% (usable pre-fit).
- Q4: -4.20% relative to synthetic; pre-fit RMSPE 4.29% (usable pre-fit).
- S46_S96: -8.77% relative to synthetic; pre-fit RMSPE 1.85% (usable pre-fit).

These service estimates describe changes in peak trips. They do not
identify ridership demand and are not reliability outcomes.

## Interpretation limits

- Donor selection and all matching variables use pre-pilot information.
- Placebo p-values are descriptive and based on a small donor set.
- Route-level APC data cannot identify full-pilot ridership effects.
- Service estimates are separate outcomes, not reliability measures.
- The fixed-service structural adjustment has not yet been estimated.
