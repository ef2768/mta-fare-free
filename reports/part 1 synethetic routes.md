# Part 1 Synthetic Routes

## Literature context

The synthetic-control method is based on Abadie, Diamond, and Hainmueller (2010), [“Synthetic Control Methods for Comparative Case Studies: Estimating the Effect of California's Tobacco Control Program”](https://doi.org/10.1198/jasa.2009.ap08746), published in the *Journal of the American Statistical Association*. Their central idea is to estimate the missing no-treatment outcome for a treated unit using a weighted average of untreated units that closely reproduces its pre-treatment behavior. The nonnegative, sum-to-one weight restrictions make the comparison transparent and prevent the model from extrapolating outside the observed donor routes.

The regularized extension is motivated by Doudchenko and Imbens (2016), [“Balancing, Regression, Difference-In-Differences and Synthetic Control Methods: A Synthesis”](https://www.nber.org/papers/w22791), which develops penalized synthetic-control estimators for settings with many potential donors and relatively few pre-treatment observations. Ridge regularization is useful here because the project has only about 12 pre-pilot months but dozens of possible comparison routes.

A second relevant extension is Abadie and L'Hour (2021), [“A Penalized Synthetic Control Estimator for Disaggregated Data”](https://doi.org/10.1080/01621459.2021.1971535). They show how penalization can address non-unique or unstable synthetic-control weights when separate controls are constructed for multiple treated units. Their specific penalty differs from the ridge penalty used here, but the underlying motivation is the same: preserve pre-treatment fit while reducing sensitivity to arbitrary donor combinations.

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

Here, \(Y_t\) is the pilot route's speed in pre-pilot month \(t\), \(X_{jt}\) is comparison route \(j\)'s speed, \(w_j\) is its weight, \(T_0\) is the number of pre-pilot months, and \(J\) is the number of comparison routes.

The model finds a weighted average of paid routes that follows the pilot route as closely as possible before free fares begin.

## Ridge regularization

With many possible donors but only about 12 pre-pilot months, multiple weight vectors can produce a very close historical fit. Ridge regularization adds a penalty for concentrated weights:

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

The penalty is larger when weight is concentrated on a few donors. For example:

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
- A large \(\lambda\) accepts some loss of fit to obtain more stable, distributed weights.

## Hyperparameter tuning using CV

We select \(\lambda\) separately for each pilot route using leave-one-pre-treatment-month-out cross-validation:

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

The notation \(\widehat{\mathbf w}_{\lambda}^{(-t)}\) means that the weights were estimated after removing pre-pilot month \(t\). We repeat this for every month and every candidate value of \(\lambda\).

\(\mathbf X_t^{\mathsf T}\) is the vector of donor-route speeds in the pre-treatment month that was left out.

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

This selects the strongest regularization whose validation error remains statistically close to the minimum.

**Pilot-period outcomes are never used to select lambda, so hyperparameter tuning does not leak treatment-period information.**

## Results - effect of regularization

### B60

$$
\widehat{\tau}_{\text{standard}}=-2.78\%,
\qquad
\widehat{\tau}_{\text{ridge}}=-2.62\%,
\qquad
\lambda=0.001.
$$

The estimate barely changes. The B60 slowdown is stable to the regularized specification.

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

The sign remains negative even though ridge distributes weight across almost every eligible donor. This shows that the negative sign is not being produced by one highly weighted comparison route.

Therefore, the data consistently show that Q4 was slower than its synthetic comparison. Whether the timing supports a causal interpretation is examined separately in the post-treatment reversal test below.

### S46/S96

$$
\widehat{\tau}_{\text{standard}}=+0.84\%,
\qquad
\widehat{\tau}_{\text{ridge}}=-1.34\%,
\qquad
\lambda=0.30.
$$

The sign reverses, which means the conclusion depends on how the donor weights are stabilized. The original leave-one-donor-out analysis also ranged from approximately \(-1.49\%\) to \(+1.54\%\), so even removing a single influential donor could change the direction of the estimate.

The sign reversal and wide donor sensitivity indicate weak identification. The available data may not distinguish a small fare-free effect from normal route-specific variation for S46/S96.

## Post-treatment reversal test

The post-treatment reversal test asks whether the real-versus-synthetic speed gap moves back toward zero after fare collection resumes. If fare removal caused the pilot-period gap, removing the policy should generally reduce that gap:

$$
\left|
\widehat{\tau}_{\text{post}}
\right|
<
\left|
\widehat{\tau}_{\text{pilot}}
\right|.
$$

This is a diagnostic rather than a definitive causal test. A policy effect may persist because ridership and operating conditions adjust slowly, and the dataset contains only four post-pilot months.

### B60 reversal test

$$
\widehat{\tau}_{\text{pilot}}=-2.62\%,
\qquad
\widehat{\tau}_{\text{post}}=+0.23\%.
$$

The gap moves from a \(2.62\%\) slowdown to approximately zero after fares return. This is the clearest post-treatment reversal and supports the timing expected if fare removal contributed to the B60 slowdown.

### Bx18 reversal test

$$
\widehat{\tau}_{\text{pilot}}=+0.10\%,
\qquad
\widehat{\tau}_{\text{post}}=-0.04\%.
$$

Both estimates are essentially zero. There is no meaningful pilot-period effect that needs to reverse.

### M116 reversal test

$$
\widehat{\tau}_{\text{pilot}}=+0.35\%,
\qquad
\widehat{\tau}_{\text{post}}=+2.57\%.
$$

The gap does not move toward zero after the pilot. However, the pilot estimate was already very small, so this mainly indicates a later M116-specific change rather than evidence of a fare-free effect.

### Q4 reversal test

$$
\widehat{\tau}_{\text{pilot}}=-2.43\%,
\qquad
\widehat{\tau}_{\text{post}}=-3.71\%.
$$

The slowdown does not disappear after fares return; it becomes larger. If free fares were the main cause, we would prefer to see the speed gap shrink after fare collection resumed.

Therefore, the data consistently show that Q4 was slower than its synthetic comparison, but the timing does not clearly show that fare removal caused the difference. Q4-specific traffic, construction, route changes, or an unmatched local trend could produce the same pattern.

This does not prove free fares had no effect. Ridership or operating conditions could respond slowly after fares return, and we only have four post-pilot months.

### S46/S96 reversal test

$$
\widehat{\tau}_{\text{pilot}}=-1.34\%,
\qquad
\widehat{\tau}_{\text{post}}=+1.70\%.
$$

The sign reverses after fares return, but the gap overshoots zero rather than settling near it. This timing is somewhat consistent with reversal, but the pilot estimate already changes sign across model specifications and is sensitive to donor selection. The reversal therefore cannot rescue an otherwise unstable route-level estimate.

## Interpretation caveat

The regularized sensitivity analysis both expands the donor pool and applies the \(L_2\) penalty, so it does not isolate the penalty from the effect of expanding the pool. It also does not resolve the short pre-pilot period, unobserved shocks, or incomplete ridership data.

## Placebo p-value test

P-value test: so basically, we have real life (treated) vs synthetic (non-treated). the p test is when we measure how much of this difference tends to appear, when we perform it for non-treated cases: real life (non-treated vs synthetic (non-treated). this way, we can get a sense of how far the model is from real life in an untreated scenario. and then given that baseline, we can apply it to a treated scenario, giving us an idea of whether the result of the treatment is a meaningful difference on top of it.

More formally, for every paid-fare placebo route, we construct a new synthetic version of that route and calculate a fake pilot-period effect. These placebo effects estimate the size of real-versus-synthetic gaps that can appear without the fare-free policy.

The regularized placebo p-value is:

$$
p
=
\frac{
1+
\#\left\{
\left|\widehat{\tau}^{\text{placebo}}\right|
\geq
\left|\widehat{\tau}^{\text{real}}\right|
\right\}
}{
1+N_{\text{valid placebos}}
}.
$$

The absolute values count unusually large positive and negative placebo effects. The added one includes the real treatment assignment among the possible assignments and prevents a p-value of exactly zero. Placebos whose synthetic controls fit badly before the pilot are excluded.

For this test, each route uses the lambda selected from the real route's pre-treatment cross-validation. The placebo weights are re-estimated, but the pilot outcomes are not used to tune lambda.

### B60 placebo result

$$
\widehat{\tau}_{\text{ridge}}=-2.62\%,
\qquad
N_{\text{valid}}=55,
\qquad
N_{\text{extreme}}=1,
\qquad
p=\frac{1+1}{1+55}=0.036.
$$

Only one valid placebo route produced an effect at least as large in absolute value as B60. The B60 slowdown is therefore unusual relative to the regularized placebo distribution.

### Bx18 placebo result

$$
\widehat{\tau}_{\text{ridge}}=+0.10\%,
\qquad
N_{\text{valid}}=41,
\qquad
N_{\text{extreme}}=39,
\qquad
p=\frac{1+39}{1+41}=0.952.
$$

Almost every placebo effect was larger than Bx18's near-zero estimate. There is no evidence of a meaningful speed effect.

### M116 placebo result

$$
\widehat{\tau}_{\text{ridge}}=+0.35\%,
\qquad
N_{\text{valid}}=40,
\qquad
N_{\text{extreme}}=38,
\qquad
p=\frac{1+38}{1+40}=0.951.
$$

The M116 estimate is also ordinary relative to the regularized placebo distribution.

### Q4 placebo result

$$
\widehat{\tau}_{\text{ridge}}=-2.43\%,
\qquad
N_{\text{valid}}=76,
\qquad
N_{\text{extreme}}=7,
\qquad
p=\frac{1+7}{1+76}=0.104.
$$

Q4 is more unusual under the regularized specification than it was under the original specification, but about 10% of real-plus-placebo assignments remain at least as extreme. This is suggestive evidence, not strong conventional evidence at the 5% level. Its lack of a post-resumption reversal remains an important causal concern.

### S46/S96 placebo result

$$
\widehat{\tau}_{\text{ridge}}=-1.34\%,
\qquad
N_{\text{valid}}=26,
\qquad
N_{\text{extreme}}=8,
\qquad
p=\frac{1+8}{1+26}=0.333.
$$

An effect at least this large appeared in roughly one-third of the real-plus-placebo assignments. Combined with the sign reversal and donor sensitivity, this provides no convincing evidence of a fare-free speed effect.

These are permutation-style placebo p-values, not the probability that the null hypothesis is true and not the percentage of each estimated effect that is random. They measure how unusual each treated-route effect is relative to fake effects generated for routes that did not receive the policy.
