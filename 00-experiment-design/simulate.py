"""Simulate the pre-launch baselines used to design both experiments.

Read More (case 1):

Four weeks of article views under the legacy rule, before any experiment. Each view
records whether the reader reached the page end (the Read More block was visible) and
whether the view itself came from a Read More click.

Data generating process:
  * Returning users: a pool of N_RETURNING, each visiting on a given day with a
    user-specific probability (mean ~6%). New users: NEW_PER_DAY arrive per day,
    visit that day and return rarely. Weekends get WEEKEND x the traffic.
  * Views per visit day: 1 + Poisson(1.2).
  * A view reaches the page end with prob P_END. The legacy list on the article has
    S slots (S = 0, 1-3 or 4 with the shares in S_SHARES); the reader clicks one with
    prob 1 - (1 - q_u)^S, where q_u = Q_SLOT x a user-level propensity. A click
    produces the next view, tagged as coming from Read More.

Price test (case 2): paywall viewers from a month a year before the test, all at 4.99,
with 12 months of revenue, from the same DGP as ../02-price-test/simulate.py.

usage: python simulate.py [out_dir] [seed]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 811
START = pd.Timestamp("2025-08-11")
DAYS = 28
N_RETURNING = 30_000
NEW_PER_DAY = 600
P_RETURN_NEW = 0.03
WEEKEND = 0.55
P_END = 0.40
Q_SLOT = 0.035
S_SHARES = {0: 0.20, 2: 0.33, 4: 0.47}

rng = np.random.default_rng(SEED)


def hex_uuid(n):
    return np.array([f"{rng.integers(0, 2**32):08x}-{rng.integers(0, 2**16):04x}-4{rng.integers(0, 2**12):03x}-"
                     f"{rng.integers(0, 2**16):04x}-{rng.integers(0, 2**48):012x}" for _ in range(n)])


# users: returning pool plus new registrants arriving during the window
ret_id = hex_uuid(N_RETURNING)
ret_created = START - pd.to_timedelta(rng.exponential(700, N_RETURNING).astype(int) + 1, unit="D")
ret_p = rng.beta(0.6, 9.0, N_RETURNING)
new_id = hex_uuid(NEW_PER_DAY * DAYS)
new_day = np.repeat(np.arange(DAYS), NEW_PER_DAY)
user_id = np.concatenate([ret_id, new_id])
created = np.concatenate([ret_created.values, (START + pd.to_timedelta(new_day, unit="D")).values])
propensity = rng.lognormal(-0.3, 0.8, len(user_id))           # mean ~1
q_user = np.minimum(Q_SLOT * propensity, 0.9)

rows = []
s_vals, s_p = np.array(list(S_SHARES)), np.array(list(S_SHARES.values()))
for d in range(DAYS):
    day = START + pd.Timedelta(days=d)
    k = WEEKEND if day.dayofweek >= 5 else 1.0
    visitors = np.concatenate([
        np.flatnonzero(rng.random(N_RETURNING) < ret_p * k),
        N_RETURNING + np.flatnonzero((new_day == d) & (rng.random(len(new_id)) < k)),
        N_RETURNING + np.flatnonzero((new_day < d) & (rng.random(len(new_id)) < P_RETURN_NEW * k)),
    ])
    for u in visitors:
        n_views = 1 + rng.poisson(1.2)
        from_rec = False
        for _ in range(n_views):
            end = rng.random() < P_END
            S = rng.choice(s_vals, p=s_p)
            rows.append((day.date(), user_id[u], from_rec, end))
            from_rec = bool(end and rng.random() < 1 - (1 - q_user[u]) ** S)
        if from_rec:                                            # the click's own view
            rows.append((day.date(), user_id[u], True, rng.random() < P_END))

views = pd.DataFrame(rows, columns=["date", "userId", "from_read_more", "reach_page_end"])
users = pd.DataFrame({"userId": user_id, "created_at": pd.to_datetime(created).strftime("%Y-%m-%d")})
users = users[users["userId"].isin(views["userId"])]

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(parents=True, exist_ok=True)
views.to_csv(out / "baseline_views.csv", index=False)
users.to_csv(out / "users.csv", index=False)
print(f"{len(views):,} views by {views['userId'].nunique():,} users over {DAYS} days; "
      f"share from Read More {views['from_read_more'].mean():.4f}")


# ---------------------------------------------------------------- price test baseline
# Paywall viewers from the same month a year before the price test, all at 4.99, with
# 12 months of revenue. Same DGP as case 2 (see ../02-price-test/simulate.py).
P_CONSIDER, P_ANNUAL_TYPE = 0.10, 0.25
ALPHA_R, BETA_R, GAMMA_R, RENEW_SD = 0.5, 0.8, 1.6, 1.5
PRICE, ANNUAL, N_VIEWERS = 4.99, 29.99, 120_000
n = N_VIEWERS
platform = np.where(rng.random(n) < 0.72, "ANDROID", "IOS")
consider = rng.random(n) < np.where(platform == "IOS", 1.3, 0.88) * P_CONSIDER
v = rng.lognormal(np.log(10), 1.0, n)
annual_type = rng.random(n) < P_ANNUAL_TYPE
plan = np.where(consider & ~annual_type & (v >= PRICE), "1m",
                np.where(consider & annual_type & (v >= ANNUAL / 12), "12m", "free"))
p_renew = 1 / (1 + np.exp(-(ALPHA_R + BETA_R * np.log(v) - GAMMA_R * np.log(PRICE) + RENEW_SD * rng.normal(0, 1, n))))
months_paid = 1 + np.cumprod(rng.random((n, 11)) < p_renew[:, None], axis=1).sum(axis=1)
revenue = np.where(plan == "1m", PRICE * months_paid, np.where(plan == "12m", ANNUAL, 0.0))
pd.DataFrame({"userId": [f"v{i:06d}" for i in range(n)],
              "first_view": (pd.Timestamp("2022-06-01") + pd.to_timedelta(rng.integers(0, 30 * 86400, n), unit="s")).date,
              "platform": platform, "plan": plan, "revenue_12m": revenue.round(2)}
             ).to_csv(out / "baseline_paywall.csv", index=False)
print(f"price baseline: {n:,} viewers; monthly {(plan == '1m').mean():.4f}, annual {(plan == '12m').mean():.4f}, "
      f"revenue per viewer {revenue.mean():.2f} (SD {revenue.std():.2f})")
