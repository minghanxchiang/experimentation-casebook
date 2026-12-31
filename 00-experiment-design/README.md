# Chapter 0 · How I design an experiment

This is the process I go through before an A/B test goes live, step by step: what I decide,
what I compute and what I watch out for at each point. It's the design document behind both
cases in this repo, the recommender test ([case 1](../01-read-more-recommendations/)) and the
price test ([case 2](../02-price-test/)), so every step shows both. Numbers in steps 6–8 come
from simulated pre-launch data ([`simulate.py`](simulate.py), [`analysis.py`](analysis.py)).

## Step 1 · Write the hypotheses as behaviours

I start from the product question, not the metric, and rewrite each hypothesis as a behaviour
I should be able to observe if it's true.

| | Product question | What users should do if it works |
|---|---|---|
| Recommender | Readers have no starting point to explore from; the new "Read More" algorithm should help them find content worth reading | Click recommended articles more, finish them, like or bookmark them, read more in total |
| Price | The monthly plan may be underpriced; raising it from 4.99 to 5.99 should bring in more revenue | Slightly fewer viewers buy the monthly plan, some move to the annual plan, but each payer brings in more |

The price test is a good reminder that a hypothesis can predict some metrics going *down*.
Writing the expected direction of every behaviour down now saves arguing about it later.

## Step 2 · Turn behaviours into metrics

Each behaviour gets a metric with an exact formula at the unit of randomization, the user.
Then I rank them, because a test with ten equally important metrics will always find
something.

| Role | Recommender | Price |
|---|---|---|
| Primary | Read More share: views from Read More ÷ all views | 12-month revenue per paywall viewer |
| Secondary | Completion and engagement on recommended articles | Monthly and annual plan purchase rates; subscribers per viewer by month |
| Guardrail | Total views and reading time | Refund requests and paywall abandonment |
| Descriptive only | | Retention of payers |

- **Primary**: the one that decides the test, and the one I size the test for.
- **Secondary**: they explain the result. I read them with a multiple-testing correction.
- **Guardrail**: the thing the change must not break.
- **Descriptive only**: metrics measured on a subset that the treatment itself selects. Payer
  retention in the price test only exists for people who paid, and the price changes who pays,
  so it gets reported but can't decide anything (case 2 shows why).

For the price test, every metric is defined on **all viewers**, including those who never pay.
A viewer who doesn't buy has revenue 0, not a missing value. That's what keeps the comparison
randomized.

One more thing for the price test: 12-month revenue takes 12 months to observe. I enrol
viewers for a few weeks, read the purchase metrics right away, and read the primary metric
when the follow-up is complete.

## Step 3 · Choose the assignment and what to check

| Option | How | Good for | What I need to check |
|---|---|---|---|
| Simple | Last hex character of the user ID (recommender), or a random draw at the first paywall view (price) | Covers users who arrive during the test | Equal arm sizes; same share of new, dormant and abusive accounts in both arms |
| Stratified | Randomize 50/50 within strata of a pre-period variable | Guaranteed balance on what drives the outcome, and less variance | The strata actually predict the metric; users without pre-period data need separate handling |

When the situation allows, I prefer to stratify. That means the test only covers users who
already exist, and I have pre-period data on something that predicts the outcome, like their
past activity. The arms are then balanced on it by construction, and the sample size shrinks by
roughly the share of variance the strata explain.

Neither test qualified. In the recommender test, new registrants were part of the audience and
have no history. In the price test, the one thing known at the first paywall view is the
platform, and it explains only 0.2% of the variance in revenue, not worth the complexity. Both
went with simple assignment, and step 6 checks their balance. For existing users, some of the
precision can still be recovered at the analysis stage by adjusting for pre-period activity.

## Step 4 · Write the analysis plan now

Writing it before launch keeps me from picking the specification after seeing the results.

1. Sample ratio test, then balance on pre-treatment covariates. Anything imbalanced joins the
   controls.
2. OLS of each metric on the assigned arm plus controls. For the recommender, event-level
   versions use standard errors clustered by user.
3. If some users didn't get what they were assigned (in the price test, a cached page can show
   the old price), report the effect of assignment (ITT) first, and the effect of the price
   actually seen with the assigned arm as the instrument.
4. Report the primary metric first, secondary metrics with corrected p-values, then the
   guardrail, then anything descriptive, labelled as such.

## Step 5 · Make sure every metric can be computed

For each metric I trace the events it needs and check they exist.

- **Recommender:** three events were missing: the list served on each view (with the
  recommended IDs and model version), scrolls, and the moment a reader first reaches the end of
  the page. The last one matters most. It's when the block becomes visible, so without it
  there's no way to tell who was actually exposed.
- **Price:** the paywall view has to log the price actually displayed, not just the arm.
  Otherwise there's no way to measure non-compliance. The assignment has to be logged at the
  first view for every viewer, including those who never buy, since they're the denominator
  of the primary metric.

## Step 6 · Compute the baseline

I pull pre-launch data and compute three things for each test.

**Traffic.** About 2,700 people read articles on a weekday and 1,500 on a weekend day; 3.3% of
views come from Read More. The paywall gets about 4,000 new viewers a day; 5.6% buy the
monthly plan, 2.3% the annual one.

**Balance of the planned assignment.** For the recommender, applying the ID rule to baseline
users gives arms balanced on account age across nine bands (χ² p = 0.63). The price test draws
at random at the first view, so this check waits for the first days of the test.

**Mean and variance of the primary metric.** Computed the way the test will compute it:

- Read More share per user, over a window as long as the test, since a user's share over 14
  days is less noisy than over 3. Over 14 days: 2.7%, standard deviation 0.089.
- 12-month revenue per viewer, from viewers of the same month a year earlier, the latest cohort
  with a full year of follow-up: $1.58, standard deviation $6.90. Most viewers contribute $0 and
  a few long-term subscribers contribute $50 or more, so the standard deviation is more than
  four times the mean.

## Step 7 · Size the test

For a difference in means with equal arms, the users needed per group are

$$n = \frac{\left(z_{1-\alpha/2}\sqrt{2\sigma_0^2} + z_{1-\beta}\sqrt{\sigma_0^2 + \sigma_1^2}\right)^2}{\delta^2}$$

with α = 0.05, power 1 − β = 0.8 and δ the absolute effect to detect. σ₀² is the variance of the
metric without the change, σ₁² its variance in the treatment arm if the effect is real.

**Binary metrics.** Both variances follow from the rates, σ² = p(1 − p), and this is exactly what
Evan Miller's sample size calculator computes. The monthly purchase rate in the price test is
one: 6,812 viewers per group for a 20% relative change.

**Everything else.** Revenue, counts and per-user ratios like the Read More share need their
variances from somewhere else. σ₀² comes from the baseline in step 6. σ₁² can't, because nobody
has seen the treatment yet, so I use σ₀² for both and keep in mind that this is optimistic. A
lift of 20% on average rarely means 20% for everyone: some users respond a lot and others not
at all, so the treatment arm usually ends up noisier. Step 8 deals with that.

**The binary formula as an upper bound.** When the metric is bounded between 0 and 1, the
calculator is still useful: no such metric can have variance above p(1 − p), so it gives the most
users I could need. This is the number I use when there's no baseline yet. The answer lies
between the two.

| Metric | Lift | Baseline variance | Binary upper bound |
|---|---|---|---|
| Read More share (recommender, primary) | 20% | 4,208 | 14,380 |
| | 35% | 1,374 | 4,790 |
| Clicks per exposure (recommender, triggered) | 20% | 2,977 | 4,815 |
| 12-month revenue per viewer (price, primary) | 10% | 30,108 | not bounded |
| | 20% | 7,527 | not bounded |
| Monthly plan purchase (price) | 20% | 6,630 | 6,812 |

Two things stand out. For a truly binary metric, the two columns agree, since the baseline
variance *is* p(1 − p). The gap only opens for per-user shares, where a user with ten views can't
swing between 0 and 1 like a single draw. And revenue has no upper bound at all: a handful of
long-term subscribers can make its variance as large as they like, which is why it needs the
baseline.

## Step 8 · Fix the duration, then check the variance once

**Users accrue differently in the two tests.** Recommender users return, and each counts once.
Taking the first week's unique users per day and multiplying by the number of days assumes
every later day brings as many new people as the first week did; past the first week the real
curve falls below that line (left panel). Paywall viewers enter once, at their first view, so
they do accrue linearly.

**Duration comes first.** Behaviour differs between weekdays and weekends, and a new feature may
get extra clicks just for being new, so both tests run in whole weeks. I fix the length, then
work out what it can detect:

$$\text{MDE} = (z_{1-\alpha/2} + z_{1-\beta})\,\sigma\,\sqrt{2/n}$$

![Accrual of users, and what each test length can detect](figures/duration_and_mde.png)

- **Recommender, 14 days:** about 9,800 users per group, MDE 13% of the Read More share. The
  target was 20%, so there's room.
- **Price, 28 days:** 56,000 viewers per group, MDE 7.3% of revenue per viewer (6.9% of the
  monthly purchase rate). A 20% higher price with fewer buyers and faster churn could easily
  move revenue by less than that. Better to say so before launch than to call an inconclusive
  result a failure afterwards. That's what happened in case 2: revenue went up by a few cents
  per viewer, not enough to be significant.

**One pre-specified variance check.** Since σ₁² is unknown, I write one rule into the plan: on
day 7, compute the **pooled** variance of the primary metric, both arms together. If it's large
enough that the planned length no longer reaches the target, extend by whole weeks, up to four.
The recommender's standard deviation can grow by 49% before 14 days fall short of a 20% lift;
revenue's by 36% before 28 days fall short of 10%.

This isn't peeking, as long as three conditions hold:

1. **Pooled, never by arm.** Variance by arm gives away the effect; for a binary metric it
   practically *is* the effect. The pooled variance barely moves with the difference between arms.
2. **Extend only, never stop early**, and the rule is written down before launch.
3. **Look once, and don't look at the effect.** Whoever runs the check sees the variance only.

**Fallback: a triggered analysis.** Only about 40% of recommender views reach the block, so many
users never see a recommendation. Restricting to users who saw it at least once, with clicks
per exposure as the metric (baseline 7.7%), needs 2,977 users per group for a 20% lift instead
of 4,208.

## Run it

```bash
python simulate.py data       # ~3 s
python analysis.py            # ~5 s
```
