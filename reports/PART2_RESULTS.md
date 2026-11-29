# Part 2: Boarding-delay mechanism

## The basic research question

The theoretical model says charging fares causes boarding delay because passengers must tap or pay.

We would ideally measure:

> How many seconds does one passenger take to board when fares are charged versus when fares are free?

But the public data do not contain door-opening, door-closing, or individual boarding-time measurements.

Therefore, we use segment travel time as an indirect proxy.

---

# Analysis 1: Boarding-delay mechanism

## Step 1: Construct the dataset

We combine two MTA datasets.

### APC boarding data

This estimates:

- how many passengers boarded;
- at each stop;
- on each route;
- by month, weekday and hour.

APC means Automatic Passenger Counter.

The data cover January–December 2024.

### Segment travel-time data

This measures:

- average travel time between two major stops;
- the number of bus trips used to calculate that average;
- route, direction, month, weekday and hour.

For example:

> B60 northbound, from Stop A to Stop B, Mondays at 8 AM in March.

## Step 2: Match ordinary stops to segments

A travel-time segment can contain several ordinary bus stops.

Suppose a segment is:

```text
Major Stop A → Major Stop B
```

and contains:

```text
A → Stop 1 → Stop 2 → Stop 3 → B
```

We add together the estimated boardings at A, Stop 1, Stop 2 and Stop 3.

Passengers boarding at B belong to the following segment.

The mapping uses:

- route;
- direction;
- stop ID; and
- stop sequence.

Each stop is assigned to at most one segment so its passengers are not counted twice.

## Step 3: Calculate boardings per bus

For every segment-month-weekday-hour observation, we calculate:

```text
boardings per trip
    = estimated segment boardings / number of bus trips
```

Example:

```text
Estimated boardings in segment = 600
Bus trips = 50

Boardings per trip = 600 / 50 = 12
```

This is important because the travel-time outcome is also measured per bus trip.

## Step 4: Define free and paid service

For pilot routes:

- January–August 2024 = free;
- September–December 2024 = paid again.

For comparison routes:

- January–December 2024 = paid.

The pilot routes are compared with paid routes selected during Part 1 as similar donor routes.

## Step 5: Restrict the sample

The current dataset only includes weekday peak hours:

- 7–9 AM;
- 4–6 PM.

The primary analysis also removes questionable observations with:

- fewer than five bus trips; or
- more than 100 estimated boardings per trip.

These observations can create ridiculous ratios. For example, one Bx2 observation showed 1,585 boardings per trip because its denominator contained only one recorded trip.

The final primary sample contains approximately 361,000 segment-time observations.

---

# The regression

The model is:

```text
travel time
    = β1(boardings per trip)
    + β2(free fare)
    + β3(free fare × boardings per trip)
    + fixed effects
```

## What each coefficient means

### β1: normal boarding relationship

This describes how segment travel time changes as boardings increase under paid service.

More passengers generally means more time stopping and boarding.

### β2: general free-fare difference

This captures a general travel-time difference during free service that does not depend on the number of boardings.

### β3: coefficient we care about

This asks:

> Does the relationship between boardings and travel time change when fares are free?

If `β3` is negative:

> Additional boardings produce less delay when fares are free.

That would support the theory.

If `β3` is positive:

> Additional boardings are associated with more segment time under free service.

That would go against the expected mechanism.

However, this remains a proxy. Segment travel time also includes traffic, signals and other delays.

---

# Removing normal differences

Different observations are not naturally comparable.

For example:

- one segment may always be congested;
- March may differ from July;
- Mondays may differ from Fridays;
- 8 AM may differ from 4 PM.

The model removes four sets of normal differences:

1. segment fixed effects;
2. month fixed effects;
3. weekday fixed effects;
4. hour fixed effects.

Conceptually, this means we compare each observation with what is normal for:

- that particular segment;
- that month;
- that weekday; and
- that hour.

The code repeatedly removes these averages until all four sets are effectively zero. This is necessary because removing one set can partially reintroduce another.

---

# Statistical inference

The dataset has many rows, but the policy was only applied to five route groups.

Therefore, 361,000 rows do not mean we have 361,000 independent experiments.

We handle this in several ways.

## Route-clustered errors

Observations from the same route are allowed to be related.

These standard errors are reported descriptively, but they are not treated as decisive because there are only five treated route groups.

## Leave-one-route-out analysis

We repeat the model while removing:

- B60;
- Bx18;
- M116;
- Q4;
- S46/S96.

This tells us whether one route is controlling the result.

## Matched-route placebo test

We assign fake treatment to similar paid routes and ask:

> Are the real pilot routes more unusual than routes that never became free?

This uses 10,000 fake assignments.

For the boarding mechanism, this is only an equal-route diagnostic. It is not presented as the formal p-value for the pooled regression because the two calculations use different estimands.

---

# Robustness tests

We rerun the model using:

- no weighting;
- weighting by the number of bus trips;
- at least five trips;
- at least ten trips;
- trimming extreme boarding values;
- excluding Bx18;
- AM peak only;
- PM peak only.

A convincing mechanism should produce roughly similar answers across reasonable versions.

That does not happen here. AM is positive, while PM is approximately zero or slightly negative.

---

# Current result

The main interaction is:

```text
+0.0101 minutes
≈ +0.61 seconds per additional boarding
```

The 95% interval is:

```text
−0.46 to +1.67 seconds
```

Therefore, the data permit:

- a modest time saving;
- no effect;
- or a modest increase in delay.

The sign also changes across AM, PM and other specifications.

---

# Final decision rule

We only use a precise boarding-time estimate if:

- the expected negative sign appears;
- the estimate is reasonably precise;
- AM, PM and other specifications agree;
- results are not controlled by one route;
- placebo assignments support the result;
- and fixed-effect validation passes.

Only the fixed-effect validation clearly passes.

Therefore, Part 2’s formal decision is:

```text
prefer_bounds_over_point_estimate
```

In plain English:

> We successfully tested the available public data, but they cannot reliably identify the exact number of boarding seconds saved. Part 3 must show the assumptions under which free fares are worthwhile rather than pretending Part 2 produced a precise answer.

---

# Analysis 2: Boarding-intensity groups

The original model produced an inconclusive result. Its interval included a small time saving, no effect, and a small delay, and the morning and afternoon results did not agree.

That raised a more specific question. Free fares should not matter equally on every segment. Removing fare payment should matter more where many passengers board, and less where only one or two passengers board. The original model required every additional boarding to have the same effect.

We first test that idea with one continuous boarding-intensity slope. Higher-intensity segments performed slightly better under free fares, but the uncertainty interval is large. We therefore divide segments into four intensity groups and check whether that pattern appears across groups, across the five pilot routes, and within each route.

## Step 1: Give every segment a fixed boarding intensity

We cannot use the boardings observed during the free months to define which segments are normally busy. Those boardings were themselves changed by the fare policy.

For every segment, we instead use September–December 2024, after fares returned:

```text
fixed boarding intensity
    = total estimated boardings / total bus trips
```

Example:

```text
Boardings during the paid months = 12,000
Bus trips during the paid months = 1,000

Fixed boarding intensity = 12 boardings per trip
```

A segment is included when it has:

- at least three paid-period months;
- at least 30 usable weekday-peak observations;
- at least five bus trips in each observation;
- no observation above 100 boardings per trip.

This leaves 1,038 segments across 97 routes.

This intensity is fixed before the regression. It does not change from January to August.

The public APC data begin in January 2024, so there is no pre-pilot boarding record to use. September–December is the paid period available. Passenger behavior from the pilot may still carry over into those months, so this is a practical measure of normal boarding intensity rather than a perfectly unaffected route characteristic.

## Test 1: Continuous boarding intensity

The first test asks:

> For every ten additional normal boardings per trip, did fare-free segments perform relatively better?

The model is:

```text
travel time
    = normal segment-time effects
    + month effects
    + β1(free fare)
    + β2(free fare × fixed intensity)
```

The normal segment-time effect is a separate baseline for every combination of segment, weekday, and hour. A Monday-at-8 segment is compared with itself across months. It is not compared with a different street.

`β2` is the coefficient we care about.

If `β2` is negative:

> Segments with more normal boardings had relatively better travel times under free fares.

That would fit the boarding mechanism.

The estimate is:

```text
−0.61 seconds per 10 additional normal boardings
```

The 95% interval is:

```text
−5.20 to +3.97 seconds
```

The direction matches the mechanism: higher-intensity segments performed slightly better during free fares. A segment with 20 normal boardings per trip is estimated to have done about 0.61 seconds better than a segment with 10.

The interval is too wide to establish the result. It includes a useful improvement, no difference, and a worsening.

## Step 2: Lock in four intensity groups

One slope can hide a result that appears only on the busiest segments. We therefore sort the 1,038 segments from least busy to busiest and split them into four groups of nearly equal size.

The boundaries are the 25th, 50th, and 75th percentiles of fixed boarding intensity. They are not special theoretical cutoffs.

- Group 1, low: 0–4.8 boardings per trip, 260 segments.
- Group 2: 4.8–9.4 boardings per trip, 259 segments.
- Group 3: 9.4–15.0 boardings per trip, 259 segments.
- Group 4, high: 15.0–67.6 boardings per trip, 260 segments.

We keep four groups because the relative improvement is concentrated in the busiest quarter. A three-group split mixes that quarter with segments that performed worse and shrinks the high-versus-low comparison.

The group model allows a separate free-fare travel-time effect in each group:

```text
travel time
    = normal segment-time effects
    + month effects
    + β1(free fare in Group 1)
    + β2(free fare in Group 2)
    + β3(free fare in Group 3)
    + β4(free fare in Group 4)
```

Observations with more bus trips receive more weight. The main comparison is:

```text
Group 4 effect − Group 1 effect
```

A negative comparison means the busiest segments performed better than the least busy segments under free fares.

## Group results

The estimated free-fare travel-time differences are:

- Group 1, low: **+6.3 seconds**. Interval: −5.4 to +18.1 seconds.
- Group 2: **+4.3 seconds**. Interval: −0.5 to +9.1 seconds.
- Group 3: **+6.9 seconds**. Interval: +1.1 to +12.7 seconds.
- Group 4, high: **+1.9 seconds**. Interval: −3.6 to +7.3 seconds.

All four estimates are positive. During the free months, average segment travel time was higher than the segment-time and calendar controls predict. The meaningful comparison is the size of that increase.

The busiest group had the smallest increase. Its result was 4.5 seconds better than the least busy group:

```text
Group 4 − Group 1 = −4.5 seconds
95% interval: −15.3 to +6.4 seconds
```

The pattern is not perfectly smooth. Group 3 performed worse than Group 2. The improvement appears mainly when the busiest quarter is separated from the other three.

The interval around −4.5 seconds includes zero, so this remains an uncertain descriptive pattern.

## Route-level results

The same high-versus-low comparison can be calculated separately on each pilot route. Here the high and low groups are defined within that route, using its own busiest and least busy segments.

The result is the route's January–August change minus its September–December change, for high-intensity segments compared with low-intensity segments.

- B60: **−10.5 seconds**.
- Bx18: **−7.2 seconds**.
- M116: **−10.1 seconds**.
- Q4: **+12.0 seconds**.
- S46/S96: **−8.4 seconds**.

Four routes point toward relatively better performance on their busiest segments. Q4 points strongly in the other direction.

The average of the five routes is **−4.8 seconds**.

We repeat the calculation 10,000 times after assigning the comparison to matched routes that remained paid. About 41% of those fake assignments look at least as favorable as the real pilot average. The pilot routes are therefore not unusual relative to the paid routes.

## Within-route check

The pooled groups compare busy segments on any route with quiet segments on any route. A second version divides each route's own segments into four intensity quarters. This asks whether a route's busiest segments performed better than its own quiet segments.

The within-route high-minus-low result is:

```text
−3.8 seconds
95% interval: −13.2 to +5.5 seconds
```

The direction agrees with the pooled four-group result. The interval remains wide.

## Stability of the four-group comparison

The high-minus-low result stays negative in every pre-specified version:

- primary sample: −4.5 seconds;
- excluding Bx18: −1.9 seconds;
- morning peak: −4.0 seconds;
- afternoon peak: −4.6 seconds;
- at least ten bus trips: −4.3 seconds;
- trimming the most extreme intensities: −5.5 seconds;
- within-route groups: −3.8 seconds.

The continuous slope is less stable. It becomes positive after excluding Bx18 and in the afternoon sample. The four-group comparison is the result we lock in because its direction is stable, while its exact size is not precise.

## What Analysis 2 adds

Analysis 1 asked how many seconds one additional boarding saved. Its answer remains inconclusive.

Analysis 2 asks a broader question:

> Did fare-free service perform relatively better where boarding delays should matter most?

The locked answer is a four-group pattern. The busiest segments had a smaller travel-time increase than the least busy segments, by about 4.5 seconds, and that direction is stable. The interval still includes zero, four paid-route placebo assignments out of ten produce a comparable pattern, and Q4 does not follow the other pilot routes.

Thus the intensity groups give a consistent descriptive pattern, but they do not identify the exact boarding-time saving.
