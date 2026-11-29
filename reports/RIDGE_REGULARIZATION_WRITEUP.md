# Ridge-Regularized Synthetic Control

## Standard synthetic control

For one pilot route, the standard synthetic-control model chooses comparison
route weights by solving:

```text
             1     T0                              2
w_hat = arg min  -----  SUM  [Y_t - SUM(w_j X_jt)]
          w      T0    t=1         j

subject to:

    w_j >= 0  for every donor route j

    SUM(w_j) = 1
      j
```

Definitions:

```text
Y_t    = speed of the real pilot route in pre-pilot month t
X_jt   = speed of paid comparison route j in month t
w_j    = weight assigned to comparison route j
T0     = number of pre-pilot months
J      = number of possible comparison routes
```

In words, the model finds a weighted average of paid routes that follows the
pilot route as closely as possible before free fares begin.

## Why regularization is needed

There are only about 12 pre-pilot months but potentially dozens of comparison
routes. Many different combinations of routes may therefore produce an
excellent historical fit.

A solution that depends heavily on one or two routes can have low pre-pilot
error but high variance. A change affecting one highly weighted donor could
substantially change the estimated policy effect.

## Ridge-regularized model

The ridge model adds a penalty for concentrated weights:

```text
             [ 1     T0                              2              2 ]
w_hat = arg min -----  SUM  [Y_t - SUM(w_j X_jt)]   + lambda SUM(w_j) 
          w    [ T0    t=1         j                           j     ]

subject to:

    w_j >= 0  for every donor route j

    SUM(w_j) = 1
      j
```

Equivalently:

```text
Objective = pre-pilot mean squared prediction error
            + lambda * sum of squared donor weights
```

The first term rewards historical fit. The second term discourages the model
from placing most of its weight on a small number of routes.

For example:

```text
Weights: 100%, 0%, 0%, 0%
Penalty before multiplying by lambda:

    1.00^2 + 0^2 + 0^2 + 0^2 = 1.00
```

Compared with:

```text
Weights: 25%, 25%, 25%, 25%
Penalty before multiplying by lambda:

    0.25^2 + 0.25^2 + 0.25^2 + 0.25^2 = 0.25
```

The second model receives a smaller penalty because its result does not depend
entirely on one route.

## Meaning of lambda

```text
lambda = 0:
    Ordinary synthetic control. Only pre-pilot fit matters.

Small lambda:
    Mostly prioritize fit, with a small preference for stable weights.

Large lambda:
    Accept somewhat worse fit in exchange for spreading weights across routes.
```

Lambda controls the bias-variance trade-off. A larger penalty generally
increases bias but reduces sensitivity to individual donor routes.

## Cross-validation

Lambda was selected separately for every pilot route using
leave-one-pre-treatment-month-out cross-validation.

For each candidate lambda:

1. Remove one pre-pilot month.
2. Estimate weights from the remaining months.
3. Predict the removed month.
4. Record the squared prediction error.
5. Repeat for every pre-pilot month.

The validation score is:

```text
                  1     T0                                      2
CV(lambda) =     -----  SUM [Y_t - X_t' w_hat_lambda_without_t]
                  T0    t=1
```

The one-standard-error rule then selects the largest penalty whose validation
error remains within one standard error of the minimum validation error.

This favors a more stable model when it predicts held-out months almost as
well as the minimum-error model. Pilot-period outcomes are never used to
choose lambda.

## Results

### B60

```text
Non-regularized estimate:  -2.78%
Ridge estimate:            -2.62%
Selected lambda:            0.001
```

The result barely changes. The B60 slowdown is not being created by the
original fixed top-20 donor cutoff or by one extremely unstable set of
weights.

### Bx18

```text
Non-regularized estimate:  +0.38%
Ridge estimate:            +0.10%
Selected lambda:            0.30
```

The estimate moves closer to zero. Both models indicate essentially no speed
effect.

### M116

```text
Non-regularized estimate:  +0.97%
Ridge estimate:            +0.35%
Selected lambda:            0.03
```

The small positive estimate also moves toward zero. There is no convincing
evidence of a meaningful speed effect.

### Q4

```text
Non-regularized estimate:  -1.78%
Ridge estimate:            -2.43%
Selected lambda:            1.00
```

The ridge model spreads weight across almost every eligible donor, but the
estimated effect remains negative. The sign is therefore stable to this
regularized specification. The earlier placebo and post-pilot evidence remains
weak, so this does not by itself prove that free fares caused the slowdown.

### S46/S96

```text
Non-regularized estimate:  +0.84%
Ridge estimate:            -1.34%
Selected lambda:            0.30
```

The sign reverses. This indicates substantial specification sensitivity, so
the S46/S96 estimate should not be interpreted as a reliable policy effect.

## Overall results

```text
Equal-route average without ridge:  -0.47%
Equal-route average with ridge:      -1.19%
```

The change in the average is largely driven by the unstable S46/S96 estimate.
The route-specific conclusions are more useful:

```text
B60:       Stable slowdown of approximately 2.6% to 2.8%
Bx18:      Approximately zero
M116:      Approximately zero
Q4:        Negative estimate of approximately 1.8% to 2.4%,
           but weak causal diagnostics
S46/S96:   Unstable and not interpretable
```

## Qualification

The regularized sensitivity analysis makes two linked changes:

1. It uses every route passing the hard eligibility rules instead of only the
   20 nearest routes.
2. It applies an L2 penalty to stabilize the weights.

Therefore, the comparison does not isolate the ridge penalty from the effect
of expanding the donor pool.

Ridge regularization also does not solve the short pre-pilot period,
unobserved route-specific shocks, incomplete ridership data, or remaining
causal uncertainty.
