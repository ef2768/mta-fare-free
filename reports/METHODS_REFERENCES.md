# Synthetic-control methods and regularization

## Foundational synthetic control

Abadie, Alberto, Alexis Diamond, and Jens Hainmueller (2010), “Synthetic
Control Methods for Comparative Case Studies: Estimating the Effect of
California’s Tobacco Control Program,” *Journal of the American Statistical
Association* 105(490), 493–505.

- DOI: https://doi.org/10.1198/jasa.2009.ap08746
- Author manuscript: https://dspace.mit.edu/entities/publication/89e84a6e-7bb5-4327-bfef-53a86a0c8bab

This is the direct reference for constructing a counterfactual as a
nonnegative weighted average of untreated units whose weights sum to one, and
for assessing effects with in-space placebo assignments.

## Regularized and penalized extensions

Doudchenko, Nikolay, and Guido Imbens (2016), “Balancing, Regression,
Difference-In-Differences and Synthetic Control Methods: A Synthesis,” NBER
Working Paper 22791.

- DOI: https://doi.org/10.3386/w22791
- Paper: https://www.nber.org/papers/w22791

This paper develops a broader framework using ridge, lasso, or elastic-net
penalties when many donor weights must be estimated from a limited
pre-treatment period.

Abadie, Alberto, and Jérémy L’Hour (2021), “A Penalized Synthetic Control
Estimator for Disaggregated Data,” *Journal of the American Statistical
Association* 116(536), 1817–1834.

- DOI: https://doi.org/10.1080/01621459.2021.1971535
- Author manuscript: https://economics.mit.edu/sites/default/files/publications/A%20Penalized%20Synthetic%20Control%20Estimator%20for%20Disagg.pdf

Their penalty is based on treated–donor characteristic distance rather than
the simple ridge weight penalty used in the current sensitivity analysis. It
provides a directly relevant next extension for multiple route-level treated
units.

## Ridge sensitivity implemented here

For pre-pilot treated outcomes `y`, donor matrix `X`, and weights `w`, the
implemented estimator solves:

```text
minimize  mean((y - Xw)^2) + lambda * sum(w^2)
subject to w >= 0 and sum(w) = 1
```

The first term rewards pre-pilot fit. The second discourages a solution that
depends heavily on one or two routes. Lambda is selected separately for each
treated route by leave-one-pre-month-out cross-validation and the
one-standard-error rule. Pilot outcomes are never used to select lambda.

See `reports/REGULARIZED_SYNTH_RESULTS.md` for the resulting sensitivity
estimates.

## Placebo p-values

Each selected paid route is temporarily treated as if it had received the
pilot. A synthetic control and fake pilot effect are calculated for it. Poorly
fit placebos are removed, and the route-level value is:

```text
p = (1 + number of valid placebo effects at least as large as the real effect)
    / (1 + number of valid placebos)
```

This is a permutation-style rank measure, not the probability that the null
hypothesis is true. It asks how unusual the treated route’s estimated effect
is relative to comparable fake treatment assignments.
