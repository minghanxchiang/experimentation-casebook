# Case 1 · Did the new recommender win, or did it just fill empty slots?

A content platform replaces the rule behind its "Read More" block. The **legacy rule** shows
the same author's most recent other articles, so an article by an author with few other
articles gets a short list, sometimes none. The **new algorithm** always fills four slots with
articles from across the platform. A 30-day user-level A/B test compares the two.

Two traps make the naive readout wrong:

1. **The metric favours the legacy rule.** Readers often return to authors they already read,
   so same-author lists "get hit" by reads that never came from the block. A hit rate built on
   "any later read of a listed article" rewards the legacy rule for this.
2. **"The algorithm wins" can mean two things.** It recommends better articles, or it simply
   shows something where the legacy rule showed little or nothing. The obvious fix, comparing
   only views where both lists have four items, conditions on a post-treatment variable.

> The data is simulated. The case is adapted from a real experiment, and the analysis
> follows the structure of the original code; no real data, names or numbers are used.

## Data generating process ([`simulate.py`](simulate.py))

| | |
|---|---|
| Users | 36,000; 22,999 open at least one article in the window. Assigned by the last hex character of the user ID (8 of 16 characters → treatment) |
| Articles | 6,935 by 2,500 authors. **S** = number of other articles by the same author, capped at 4 = length of the legacy list. S is a property of the article, fixed before treatment |
| Exposure | The block is visible only if the reader reaches the page end (40% of views) |
| Clicks | Each listed slot is clicked with the **same** probability under both rules (1.2% × user propensity × article engagement). Engagement is higher on S = 4 articles |
| Attribution | A click opens the article tagged `utm_medium=rec`; 10% of clicks lose the tag |
| Organic reads | 35% of organic views go to an author the user has read before |

**Planted truth:** the algorithm is no better per slot. Its whole effect comes from the extra
slots on articles with S < 4, and on S = 4 articles it is exactly zero. `truth.json` stores the
implied effect per stratum, computed from each exposed view's two potential outcomes.

## Analysis ([`analysis.py`](analysis.py), a [marimo](https://marimo.io) notebook)

**Checks before outcomes.** No sample ratio mismatch (11,475 vs 11,524 users, χ² p = 0.75).
Signup source (χ² p = 0.79) and account age (p = 0.65) are balanced. The manipulation check confirms the treatment
changed the lists: 4.0 vs 2.6 items per list, 24.5 vs 11.9 distinct articles recommended per user.

**1. The hit-rate effect depends on how a "hit" is defined.**

![Treatment effect on hit rate under five definitions](figures/hit_rate_by_definition.png)

Every definition that lets organic reads count as hits shows the new algorithm losing
(−3 pp with a 1h window, −19 to −20 pp without one). Requiring a tagged click within 1h of a view whose block was actually seen
(the strict definition) turns the effect positive: +0.9 pp (SE 0.2). Treatment users are also
more likely to read at least one recommended article at all (+2.3 pp on 8.1%).

**2. Where the gain comes from.**

S is fixed by the article before treatment, so stratifying on it keeps each comparison
randomized. The unit is each user's first exposed view: no click can happen before it, so the
sample has the same composition in both arms (later views do not, because treatment clicks
lead to more views).

![Effect by legacy list length, against the planted truth](figures/effect_by_legacy_list_length.png)

| Stratum | Estimate (SE) | True effect |
|---|---|---|
| Pooled | +1.11 pp (0.30) | +1.19 pp |
| S = 0: legacy shows nothing | +3.21 pp (0.41) | +2.93 pp |
| S = 1–3: legacy list is partial | +2.23 pp (0.48) | +1.81 pp |
| S = 4: both lists are full | −0.52 pp (0.52) | 0 |
| Filter on realised list length = 4 (wrong) | −1.51 pp (0.44) | — |

The strata recover the planted structure: the whole gain comes from filling empty slots.
Filtering on the realised list length instead compares all treatment views with control views
on S = 4 articles only. Those articles have more engaged readers, so the filter makes the
algorithm look significantly *worse* than a rule it actually ties with.

**Decision this supports:** ship, since the block now shows something where it used to show
little or nothing, but do not credit the gain to the ranking model. Improving the model needs its
own test on S = 4 articles, where it competes head to head.

## Run it

```bash
pip install -r ../requirements.txt
python simulate.py data          # ~5 s, writes data/events.csv, users.csv, truth.json
python analysis.py               # ~30 s, prints all tables, writes figures/
marimo edit analysis.py          # or open it as a notebook
```

Not included from the original analysis: downstream engagement outcomes (completion,
reading time, reactions, profile visits) and the event-level variants of every specification.
