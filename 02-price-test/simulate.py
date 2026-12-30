"""Simulate a monthly-plan price test: 4.99 (control) vs 5.99 (treatment).

Setting: a subscription app shows a paywall with a monthly plan and an annual plan.
Paywall viewers are randomized; treatment sees the monthly plan at 5.99 instead of
4.99. The annual plan costs 29.99 in both arms.

Data generating process:
  * A share of viewers (P_CONSIDER) would consider paying. Each has a monthly
    willingness to pay v ~ lognormal; a share (P_ANNUAL_TYPE) prefers commitment.
  * Annual types buy the annual plan if v >= 29.99 / 12. Others buy the monthly
    plan if v >= the price they see; a share (P_SWITCH) of those priced out by
    5.99 move to the annual plan instead.
  * Monthly payers renew each month with probability
        sigmoid(ALPHA + BETA * log(v) - GAMMA * log(price) + RENEW_SD * z),
    z ~ N(0, 1) a user-level loyalty term. Price lowers renewal for everyone
    (direct effect, GAMMA). Payers with higher v renew more (BETA), and 4.99
    payers include low-v users whom 5.99 prices out, which pulls the 4.99 payers'
    retention down (composition) and hides part of the direct effect.
    Levels are calibrated to the original experiment: about half renew once,
    under a tenth are still paying after 11 months.
  * Non-compliance: NC_TREAT of treatment viewers see 4.99, NC_CONTROL of control
    viewers see 5.99.

The same uniform draws decide renewal under both prices, so truth.json can store
each month's true effect of 5.99 vs 4.99 on retention among always-buyers (users
who buy the monthly plan at either price), plus the true ITT effects.

usage: python simulate.py [out_dir] [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
N_VIEWERS = 120_000
P_CONSIDER = 0.10
P_ANNUAL_TYPE = 0.25
P_SWITCH = 0.30
ALPHA, BETA, GAMMA, RENEW_SD = 0.5, 0.8, 1.6, 1.5
NC_TREAT, NC_CONTROL = 0.02, 0.003
P0, P1, ANNUAL = 4.99, 5.99, 29.99
MONTHS = 12
START = pd.Timestamp("2023-06-01")

rng = np.random.default_rng(SEED)
n = N_VIEWERS
user_id = np.array([f"u{i:06d}" for i in rng.permutation(n)])
treatment = rng.random(n) < 0.5
platform = np.where(rng.random(n) < 0.72, "ANDROID", "IOS")
consider = rng.random(n) < np.where(platform == "IOS", 1.3, 0.88) * P_CONSIDER
v = rng.lognormal(np.log(10), 1.0, n)
annual_type = rng.random(n) < P_ANNUAL_TYPE
switch_u = rng.random(n)
renew_u = rng.random((n, MONTHS - 1))
loyalty = rng.normal(0, 1, n)

seen = np.where(treatment, np.where(rng.random(n) < NC_TREAT, P0, P1),
                np.where(rng.random(n) < NC_CONTROL, P1, P0))


def choose(price):
    """plan under a given monthly price: 0 free, 1 monthly, 12 annual"""
    monthly = consider & ~annual_type & (v >= price)
    priced_out = consider & ~annual_type & (v < price) & (v >= P0)
    annual = consider & ((annual_type & (v >= ANNUAL / 12)) | (priced_out & (switch_u < P_SWITCH)))
    return np.where(monthly, 1, np.where(annual, 12, 0))


def alive(price):
    """active in months 1..11 if the monthly plan is bought at this price"""
    p_renew = 1 / (1 + np.exp(-(ALPHA + BETA * np.log(v) - GAMMA * np.log(price) + RENEW_SD * loyalty)))
    return np.cumprod(renew_u < p_renew[:, None], axis=1).astype(bool)


def revenue(plan, price, alive_m):
    return np.where(plan == 1, price * (1 + alive_m.sum(axis=1)), np.where(plan == 12, ANNUAL, 0.0))


plan_at = {P0: choose(P0), P1: choose(P1)}
plan = np.where(seen == P1, plan_at[P1], plan_at[P0])
alive_at = {P0: alive(P0), P1: alive(P1)}
alive_m = np.where((seen == P1)[:, None], alive_at[P1], alive_at[P0])

# ------------------------------------------------------------------ logs
viewers = pd.DataFrame({"userId": user_id, "platform": platform, "treatment": treatment,
                        "view_599": (seen == P1).astype(int),
                        "first_view": (START + pd.to_timedelta(rng.integers(0, 30 * 86400, n), unit="s"))})
sku = np.where(seen == P1, "monthly_599", "monthly_499")
rows = []
for i in np.flatnonzero(plan > 0):
    t0 = viewers.at[i, "first_view"] + pd.Timedelta(minutes=float(rng.exponential(10)))
    if plan[i] == 12:
        rows.append((user_id[i], "annual_2999", 0, ANNUAL, t0))
        continue
    rows.append((user_id[i], sku[i], 0, seen[i], t0))
    for m in range(1, MONTHS):
        if not alive_m[i, m - 1]:
            break
        rows.append((user_id[i], sku[i], m, seen[i], t0 + pd.DateOffset(months=m)))
purchases = pd.DataFrame(rows, columns=["userId", "productId", "month", "amount", "time_purchase"])

# ------------------------------------------------------------------ truth
always = consider & ~annual_type & (v >= P1)          # buy monthly at either price
ret_effect = (alive_at[P1][always].mean(axis=0) - alive_at[P0][always].mean(axis=0))
rev_itt = revenue(plan_at[P1], P1, alive_at[P1]).mean() - revenue(plan_at[P0], P0, alive_at[P0]).mean()
truth = {
    "retention_effect_always_buyers_by_month": {m + 1: round(float(x), 4) for m, x in enumerate(ret_effect)},
    "retention_always_buyers_at_499": {m + 1: round(float(x), 4) for m, x in enumerate(alive_at[P0][always].mean(axis=0))},
    "retention_always_buyers_at_599": {m + 1: round(float(x), 4) for m, x in enumerate(alive_at[P1][always].mean(axis=0))},
    # ITT on P(active subscriber in month m) over ALL viewers: monthly payers still paying,
    # plus annual subscribers (active all 12 months); full compliance
    "itt_active_by_month": {m + 1: round(float(x), 4) for m, x in enumerate(
        ((plan_at[P1] == 1)[:, None] & alive_at[P1] | (plan_at[P1] == 12)[:, None]).mean(axis=0)
        - ((plan_at[P0] == 1)[:, None] & alive_at[P0] | (plan_at[P0] == 12)[:, None]).mean(axis=0))},
    "itt_if_full_compliance": {
        "monthly_purchase": round(float((plan_at[P1] == 1).mean() - (plan_at[P0] == 1).mean()), 4),
        "annual_purchase": round(float((plan_at[P1] == 12).mean() - (plan_at[P0] == 12).mean()), 4),
        "revenue_12m_per_viewer": round(float(rev_itt), 4)},
    "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
}

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(parents=True, exist_ok=True)
viewers.to_csv(out / "viewers.csv", index=False)
purchases.to_csv(out / "purchases.csv", index=False)
(out / "truth.json").write_text(json.dumps(truth, indent=2))
print(f"{n:,} viewers; monthly buyers {(plan == 1).sum():,}, annual {(plan == 12).sum():,}; "
      f"{len(purchases):,} purchase rows")
print(json.dumps({k: truth[k] for k in ["itt_if_full_compliance"]}),
      "retention m1/m6/m11:", ret_effect[[0, 5, 10]].round(4))
