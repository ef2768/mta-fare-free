# Ridge-Regularized Synthetic Control

## Standard synthetic control

For one pilot route, the standard model selects donor weights by solving:

$$
\widehat{\mathbf w}
=
\underset{\mathbf w}{\operatorname{arg\,min}}
\;
\frac{1}{T_0}
\sum_{t=1}^{T_0}
\left(
Y_t-\sum_{j=1}^{J}w_jX_{jt}
\right)^2
$$

subject to:

$$
w_j \geq 0
\quad\text{for every }j,
\qquad
\sum_{j=1}^{J}w_j=1.
$$

Here, \(Y_t\) is the pilot route's speed in pre-pilot month \(t\),
\(X_{jt}\) is comparison route \(j\)'s speed, \(w_j\) is its weight,
\(T_0\) is the number of pre-pilot months, and \(J\) is the number of
comparison routes.

The model finds a weighted average of paid routes that follows the pilot route
as closely as possible before free fares begin.

## Ridge regularization

With many possible donors but only about 12 pre-pilot months, multiple weight
vectors can produce a very close historical fit. Ridge regularization adds a
penalty for concentrated weights:

$$
\widehat{\mathbf w}_{\lambda}
=
\underset{\mathbf w}{\operatorname{arg\,min}}
\left[
\frac{1}{T_0}
\sum_{t=1}^{T_0}
\left(
Y_t-\sum_{j=1}^{J}w_jX_{jt}
\right)^2
+
\lambda\sum_{j=1}^{J}w_j^2
\right]
$$

subject to the same simplex constraints:

$$
w_j\geq0,
\qquad
\sum_{j=1}^{J}w_j=1.
$$

The objective has two parts:

$$
\underbrace{
\frac{1}{T_0}
\sum_{t=1}^{T_0}
\left(
Y_t-\sum_{j=1}^{J}w_jX_{jt}
\right)^2
}_{\text{pre-pilot prediction error}}
+
\underbrace{
\lambda\sum_{j=1}^{J}w_j^2
}_{\text{ridge penalty}}.
$$

The penalty is larger when weight is concentrated on a few donors. For
example:

$$
1^2+0^2+0^2+0^2=1,
$$

whereas equal weights across four routes give:

$$
0.25^2+0.25^2+0.25^2+0.25^2=0.25.
$$

Thus:

- \(\lambda=0\) gives ordinary synthetic control.
- A small \(\lambda\) mostly prioritizes historical fit.
- A large \(\lambda\) accepts some loss of fit to obtain more stable,
  distributed weights.

## Hyperparameter tuning using CV

We select \(\lambda\) separately for each pilot route using
leave-one-pre-treatment-month-out cross-validation:

$$
CV(\lambda)
=
\frac{1}{T_0}
\sum_{t=1}^{T_0}
\left(
Y_t-\mathbf X_t^{\mathsf T}
\widehat{\mathbf w}_{\lambda}^{(-t)}
\right)^2.
$$

The notation \(\widehat{\mathbf w}_{\lambda}^{(-t)}\) means that the weights
were estimated after removing pre-pilot month \(t\). We repeat this for every
month and every candidate value of \(\lambda\).

\(\mathbf X_t^{\mathsf T}\) is the vector of donor-route speeds in the
pre-treatment month that was left out. 

**In other words, we estimate the weights using all the other pre-treatment months and then test those weights by measuring their prediction error in the month that was withheld.**

We then apply the one-standard-error rule:

$$
\widehat{\lambda}_{1SE}
=
\max
\left\{
\lambda:
CV(\lambda)
\leq
CV(\lambda_{\min})
+
SE\!\left[CV(\lambda_{\min})\right]
\right\}.
$$

This selects the strongest regularization whose validation error remains
statistically close to the minimum.

**Pilot-period outcomes are never used to select lambda, so hyperparameter tuning does not leak treatment-period information**

## Results

### B60

$$
\widehat{\tau}_{\text{standard}}=-2.78\%,
\qquad
\widehat{\tau}_{\text{ridge}}=-2.62\%,
\qquad
\lambda=0.001.
$$

The estimate barely changes. The B60 slowdown is stable to the regularized
specification.

### Bx18

$$
\widehat{\tau}_{\text{standard}}=+0.38\%,
\qquad
\widehat{\tau}_{\text{ridge}}=+0.10\%,
\qquad
\lambda=0.30.
$$

Both estimates are essentially zero.

### M116

$$
\widehat{\tau}_{\text{standard}}=+0.97\%,
\qquad
\widehat{\tau}_{\text{ridge}}=+0.35\%,
\qquad
\lambda=0.03.
$$

The small positive estimate moves toward zero.

### Q4

$$
\widehat{\tau}_{\text{standard}}=-1.78\%,
\qquad
\widehat{\tau}_{\text{ridge}}=-2.43\%,
\qquad
\lambda=1.00.
$$

The sign remains negative even though ridge distributes weight across almost
every eligible donor. This shows that the negative sign is not being produced
by one highly weighted comparison route.

The problem is causal interpretation. Q4's original placebo p-value was
\(0.40\), meaning that effects at least as unusual as Q4's appeared fairly
often when the same method was applied to routes that never became fare-free.
In addition, the estimated slowdown did not disappear after fares returned:
the original post-resumption estimate was approximately \(-2.59\%\), compared
with \(-1.78\%\) during the pilot. If free fares were the main cause, we would
prefer to see the speed gap shrink after fare collection resumed.

Therefore, the data consistently show that Q4 was slower than its synthetic
comparison, but they do not clearly show that fare removal caused the
difference. Q4-specific traffic, construction, route changes, or an unmatched
local trend could produce the same pattern.

### S46/S96

$$
\widehat{\tau}_{\text{standard}}=+0.84\%,
\qquad
\widehat{\tau}_{\text{ridge}}=-1.34\%,
\qquad
\lambda=0.30.
$$

The sign reverses, which means the conclusion depends on how the donor weights
are stabilized. The original leave-one-donor-out analysis also ranged from
approximately \(-1.49\%\) to \(+1.54\%\), so even removing a single influential
donor could change the direction of the estimate.

The original placebo p-value was \(0.53\), meaning that an effect this unusual
was common among routes that never received the policy. The post-resumption
estimate was also more positive than the pilot estimate rather than moving
cleanly back toward zero.

Together, the sign reversal, wide donor sensitivity, ordinary placebo result,
and lack of a clean post-pilot reversal indicate weak identification. The
available data cannot distinguish a small fare-free effect from normal
route-specific variation for S46/S96.

## Interpretation caveat

The regularized sensitivity analysis both expands the donor pool and applies
the \(L_2\) penalty, so it does not isolate the penalty from the effect of
expanding the pool. It also does not resolve the short pre-pilot period,
unobserved shocks, or incomplete ridership data.
