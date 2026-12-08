# Methods references

## Bus boarding / dwell time (Part 2 mechanism)

Mohring, Herbert (1972), “Optimization and Scale Economies in Urban Bus
Transportation,” *American Economic Review* 62(4), 591–604.

- JSTOR: https://www.jstor.org/stable/1806101
- Published eq. (3), p. 596: expected time per mile = running time +
  passenger-handling time × boardings/alightings + expected stop time
  (1971 discussion paper numbered this identity as eq. 17).
- Appendix, p. 603: ε ≈ 2.6 s to board in New York with fare collection;
  ε ≈ 1.5 s for London loading/unloading and New York unloading.

Parry, Ian W. H., and Kenneth A. Small (2009), “Should Urban Transit
Subsidies Be Reduced?” *American Economic Review* 99(3), 700–724.

- DOI: https://doi.org/10.1257/aer.99.3.700
- Published eq. (3c): bus in-vehicle time with linear dwell
  (occupancy × average boarding+alighting dwell / trip length). Equation
  number matches the 2009 preprint; exact print page of (3c) within
  700–724 not re-verified from a paginated PDF here.
- Online appendix (“Dwell times,” App-14 in authors’ materials): 4.275 s
  per passenger for U.S. cities (boarding and alighting together; midrange
  TRB 2000 Exhibit 27-9, cash payment, two doors); 3.375 s for London
  under prepayment.

Neither paper estimates a Free × boardings interaction; that term is
original to the Part 2 segment regression in this project.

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
