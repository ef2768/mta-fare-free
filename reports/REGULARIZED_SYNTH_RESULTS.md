# Cross-validated ridge synthetic-control sensitivity

The regularized model uses every donor passing the frozen same-borough,
coverage, and historical stop-overlap rules. It minimizes pre-pilot mean
squared speed error plus `lambda * sum(weight^2)` under nonnegative
weights that sum to one.

`lambda` is selected separately for each treated route by leave-one-month-
out pre-pilot cross-validation and the one-standard-error rule. No pilot
outcome is used to choose it.

## Results

- B60: baseline -2.78%; ridge -2.62%; lambda=0.001; 56 eligible donors; effective donor count 4.8; maximum weight 39.7%; ridge pre-fit RMSPE 0.35%.
- BX18AB: baseline +0.38%; ridge +0.10%; lambda=0.3; 44 eligible donors; effective donor count 13.7; maximum weight 12.7%; ridge pre-fit RMSPE 1.36%.
- M116: baseline +0.97%; ridge +0.35%; lambda=0.03; 41 eligible donors; effective donor count 14.1; maximum weight 13.5%; ridge pre-fit RMSPE 0.63%.
- Q4: baseline -1.78%; ridge -2.43%; lambda=1; 77 eligible donors; effective donor count 67.3; maximum weight 2.6%; ridge pre-fit RMSPE 1.32%.
- S46_S96: baseline +0.84%; ridge -1.34%; lambda=0.3; 28 eligible donors; effective donor count 10.2; maximum weight 18.5%; ridge pre-fit RMSPE 0.99%.

The effective donor count is `1 / sum(weight^2)`. It is larger when
weight is spread across routes and smaller when a few routes dominate.

This is a stability sensitivity analysis. It does not fix the short
12-month pre-period or create missing ridership information.
