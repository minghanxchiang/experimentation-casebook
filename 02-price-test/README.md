# Case 2 · Does a higher price hurt retention?

A subscription app tests its monthly plan at **5.99** against the current **4.99**. Paywall
viewers are randomized; the annual plan stays at 29.99 in both arms. The question from the
business: do 5.99 subscribers churn faster?

The trap: **retention only exists for people who pay, and price changes who pays.** The 4.99
payers include people with a lower willingness to pay, whom 5.99 prices out, and those people
churn sooner. A comparison of 4.99 payers with 5.99 payers therefore mixes the effect of price
with a change in who the payers are. An instrumental variable on the assigned arm does not
fix this: IV corrects non-compliance, not selection.

> The data is simulated. The case is adapted from a real pricing experiment; no real data,
> product names or numbers are used. The checks, the plan-choice ITT and the payer comparison
> follow the original analysis. The ITT on subscribers and revenue per viewer is added here.

## Data generating process ([`simulate.py`](simulate.py))

| | |
|---|---|
| Viewers | 120,000, randomized 50/50. 10% would consider paying (more on iOS) |
| Willingness to pay | v ~ lognormal, median 10 per month. A quarter of considerers prefer the annual plan |
| Plan choice | Monthly plan if v ≥ the price seen. 30% of those priced out by 5.99 buy the annual plan instead |
| Renewal | Each month with probability sigmoid(0.5 + 0.8 · log v − 1.6 · log price + 1.5 · z), z a user-level loyalty term: price lowers renewal for everyone, and higher-v payers renew more. Calibrated to the original experiment: about half renew once, under a tenth still pay after 11 months |
| Non-compliance | 2% of treatment viewers see 4.99; 0.3% of control viewers see 5.99 |

The same random draws decide renewal at both prices, so `truth.json` holds the true effect of
5.99 on retention for **always-buyers** (people who buy the monthly plan at either price) and
the true ITT effects.

## Analysis ([`analysis.py`](analysis.py))

**Checks.** Compliance: 2.7% of treatment payers bought at 4.99, 0.3% of control payers at
5.99. Platform is balanced among viewers (p = 0.34) and between 4.99 and 5.99 payers (p = 0.19). As the
original analysis noted, payers that look alike on observables can still differ in willingness
to pay.

**1. Payer retention: the point estimate, and which way it is biased.**

![Payer retention by group and the 5.99 − 4.99 difference](figures/retention_payers.png)

The per-month IV on payers (the original specification) shows 5.99 payers retaining worse:
−4.6 pp after one month (SE 1.3), shrinking to −0.4 pp by month 11 (SE 0.6). Read causally,
the higher price costs about 2 to 5 pp of retention early on and little later.

That reading cannot be taken at face value, because the two payer groups differ. But the
direction of the bias can be argued with one assumption, the one the original analysis made:
the extra 4.99 payers, whom 5.99 prices out, have a lower willingness to pay and churn sooner.
They pull the 4.99 group's retention *down*, which makes 5.99 look better than it is. So the
payer comparison understates the harm, and −4.6 pp is closer to a floor than to an
overestimate.

The simulation confirms it. In the left panel, 5.99 payers (solid blue) are the same people
as the always-buyers (dashed blue): everyone who pays 5.99 would also pay 4.99. The 4.99
payers (solid orange) sit below what those same always-buyers would do at 4.99 (dashed
orange). The causal effect is the gap between the dashed lines: −5.0 pp at month 1 and
−2.0 pp at month 11, so by month 11 the payer comparison has lost most of it (right panel).

Formal fixes exist but are not used. Lee bounds rely only on randomization and monotonicity,
yet their interval always contains the payer comparison, so they cannot overturn it.
Principal-score weighting gives a point estimate only by assuming observed covariates capture
willingness to pay.

**2. Subscribers per viewer: the same monthly table, without conditioning.**

![Subscribers per viewer, ITT and IV, with the truth](figures/subscribers_per_viewer.png)

The fix for the selection problem is to keep every viewer in the sample. A viewer who never
paid is not missing: they are "not subscribed" in every month. Annual subscribers count as
subscribed for the whole year. Randomization makes the two arms comparable, so the difference
is causal. The code is the payer analysis run on all viewers: ITT by assigned arm, and IV with
the price actually seen, instrumented by the arm.

5.99 lowers the share of viewers subscribed after one month by 0.28 pp (95% CI −0.53 to −0.03)
on a base of 5.2%. The gap closes by month 6 (−0.02 pp) and is +0.09 pp by month 11, not
significant: the annual plan, which keeps its price, takes in some of the buyers lost to 5.99
and keeps them all year. The estimates track the true effect closely. IV and ITT are
practically identical, as non-compliance is under 3%.

This answers a different question from section 1. It is the effect on how many subscribers
the paywall produces, combining conversion, plan choice and retention, not the effect of
price on a given subscriber.

**3. Revenue per viewer.**

![ITT among all viewers](figures/itt_viewers.png)

Across all viewers, 5.99 reduces monthly-plan purchases by 0.32 pp (SE 0.13) and shifts some
of them to the annual plan (+0.13 pp, SE 0.09). **12-month revenue per viewer rises by $0.07
(SE 0.04, p = 0.08)** on a base of $1.54; the true value is $0.04. Revenue per viewer already
includes conversion, plan mix, price and churn, so it answers "should we raise the price?"
without the selection problem.

**Decision this supports:** the higher price brings in more per payment but loses buyers and
renewals. Over 12 months the net is a few cents per viewer and not significant, and the number
of subscribers is back to even by month 6. The test does not establish a revenue gain. On
retention, report that 5.99 payers retain worse and that this likely understates the effect
of price on a given subscriber.

The estimates use one simulation seed. Over five seeds, the revenue ITT was within 0.3 to 1.5 SE
of the truth in four and 2.3 SE off in the fifth.

## Run it

```bash
python simulate.py data       # ~2 s
python analysis.py            # ~5 s, prints all tables, writes figures/
```
