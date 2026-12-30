"""Simulate the event log of a "Read More" recommendation A/B test.

Setting: a content platform shows a "Read More" block at the bottom of each
article. The legacy rule fills it with the same author's most recent other
articles, so the list can hold fewer than four items. The new algorithm always
fills four slots with articles from across the platform.

Data generating process (all parameters below):
  * Articles belong to authors. S = number of articles the legacy rule can show
    on an article = min(4, author's other articles). S is fixed per article,
    before treatment.
  * Users are assigned by the last hex character of their ID.
  * A session is a chain of article views. Each view serves a recommendation
    list. The user reaches the page end with prob P_END; only then can a slot
    be clicked. Each slot is clicked with prob Q_SLOT x user propensity, the
    SAME for legacy and algorithm slots: the algorithm is no better per slot.
    The treatment effect therefore comes only from the extra slots on
    articles with S < 4; on S = 4 articles it is exactly zero.
  * Baseline engagement differs by stratum (ENGAGE): readers of prolific
    authors (S = 4) click more. This does not change the per-slot equality of
    the two arms, but it makes S a confounder for any comparison across strata.
  * A click opens the article with utm_medium = 'rec'; UTM_KEEP of clicks keep
    the tag. Users also read articles organically, often by authors they have
    read before, so same-author lists get "hits" without any click.

Writes events.csv, users.csv and truth.json (the stratum-level effects implied
by the DGP, computed from each exposed event's potential outcomes).

usage: python simulate.py [out_dir]
"""
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20260129
N_USERS = 36_000
N_AUTHORS = 2_500
START = pd.Timestamp("2026-01-29 02:00:00")
DAYS = 30

P_END = 0.40            # reach the bottom of an article (Read More block exposed)
Q_SLOT = 0.012          # click prob per listed slot, same for legacy and algorithm
UTM_KEEP = 0.90         # rec clicks that keep utm_medium = 'rec'
P_AFFINITY = 0.35       # organic view goes to an author the user has read
P_CONTINUE = 0.45       # another organic view after a view without a click
MAX_DEPTH = 8
TREATMENT_CHARS = set("0245bdef")

rng = np.random.default_rng(SEED)
uuid_rng = np.random.default_rng(SEED + 1)


def new_uuid():
    return str(uuid.UUID(bytes=uuid_rng.bytes(16), version=4))


# ---------------------------------------------------------------- articles
size_type = rng.choice(3, N_AUTHORS, p=[0.55, 0.30, 0.15])
n_articles = np.where(size_type == 0, 1,
             np.where(size_type == 1, rng.integers(2, 5, N_AUTHORS), rng.integers(5, 13, N_AUTHORS)))
art_author = np.repeat(np.arange(N_AUTHORS), n_articles)
n_art = len(art_author)
art_id = np.array([new_uuid()[:8] + f"{i:05d}" for i in range(n_art)])
art_rank = np.concatenate([np.arange(k) for k in n_articles])     # 0 = most recent
popularity = rng.lognormal(0, 1.2, n_art)
popularity /= popularity.sum()
cum_pop = np.cumsum(popularity)
cum_pop[-1] = 1.0


def draw_popular(k):
    return np.searchsorted(cum_pop, rng.random(k))

by_author = {}
for i, a in enumerate(art_author):
    by_author.setdefault(a, []).append(i)
legacy_list = []
for i, a in enumerate(art_author):
    others = sorted((j for j in by_author[a] if j != i), key=lambda j: art_rank[j])
    legacy_list.append(others[:4])
S = np.array([len(l) for l in legacy_list])
# readers of prolific authors click more: the strata differ in baseline engagement
ENGAGE = {0: 0.7, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.4}
engage = np.array([ENGAGE[s] for s in S])

# ---------------------------------------------------------------- users
sources = np.array(["organic", "email-notification", "search", "social"])
user_id = np.array([new_uuid() for _ in range(N_USERS)])
group = np.where([u[-1] in TREATMENT_CHARS for u in user_id], "treatment", "control")
src = rng.choice(sources, N_USERS, p=[0.45, 0.15, 0.30, 0.10])
age_days = np.round(rng.exponential(400, N_USERS)).astype(int)
created = START - pd.to_timedelta(age_days * 86400 + rng.integers(0, 86400, N_USERS), unit="s")
activity = rng.gamma(0.8, 1.0, N_USERS) * np.select(
    [src == "email-notification", src == "search"], [1.6, 0.8], 1.0) * np.where(age_days < 30, 1.4, 1.0)
click_prop = rng.lognormal(-0.18, 0.6, N_USERS)                     # mean ~1
n_sessions = rng.poisson(activity * 2.5)

# ---------------------------------------------------------------- sessions
rows, truth_rows = [], []


def emit(ts, event, uid, payload):
    rows.append((ts, event, uid, json.dumps({"userId": uid, **payload}, ensure_ascii=False)))


def organic_pick(read_authors):
    if read_authors and rng.random() < P_AFFINITY:
        a = rng.choice(sorted(read_authors))
        return rng.choice(by_author[a])
    return int(draw_popular(1)[0])


for u in range(N_USERS):
    uid, treated = user_id[u], group[u] == "treatment"
    q_user = Q_SLOT * click_prop[u]
    read_authors, first_exposed = set(), True
    for _ in range(n_sessions[u]):
        t = rng.uniform(0, DAYS * 86400 - 7200)         # seconds since START
        art, utm = organic_pick(read_authors), None
        for _depth in range(MAX_DEPTH):
            emit(t, "user_view_note", uid, {"noteId": art_id[art], "utm": {"utm_medium": utm}})
            read_authors.add(art_author[art])
            t_rm = t + rng.uniform(0.2, 2)
            if treated:
                cand = dict.fromkeys(c for c in draw_popular(12) if c != art)
                rec = list(cand)[:4]
            else:
                rec = legacy_list[art]
            emit(t_rm, "serve_read_more_list", uid,
                 {"noteId": art_id[art], "recommended_note_list": [art_id[c] for c in rec]})
            clicked, t_end = None, None
            q = min(q_user * engage[art], 0.9)
            if rng.random() < P_END:
                t_end = t + rng.exponential(180)
                emit(t_end, "user_reach_page_end", uid, {"noteId": art_id[art]})
                # potential outcomes of this exposed event: P(rec-tagged click) under each arm
                p1 = UTM_KEEP * (1 - (1 - q) ** 4)
                p0 = UTM_KEEP * (1 - (1 - q) ** S[art])
                truth_rows.append((S[art], p1 - p0, first_exposed))
                first_exposed = False
                for c in rec:
                    if rng.random() < q:
                        clicked = c
                        break
            if clicked is not None:
                t = t_end + rng.exponential(20)
                art, utm = clicked, ("rec" if rng.random() < UTM_KEEP else None)
            elif rng.random() < P_CONTINUE:
                t = (t_end if t_end is not None else t) + rng.exponential(900)
                art, utm = organic_pick(read_authors), None
            else:
                break

ev = pd.DataFrame(rows, columns=["time_stamp", "event", "userid", "value"]).sort_values("time_stamp")
ev = ev[ev["time_stamp"] < DAYS * 86400]
ev["time_stamp"] = START + pd.to_timedelta(ev["time_stamp"], unit="s")
ev.insert(0, "date", ev["time_stamp"].dt.date.astype(str))
ev["time_stamp"] = ev["time_stamp"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]

users = pd.DataFrame({"userId": user_id, "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
                      "utm_source": src})

tr = pd.DataFrame(truth_rows, columns=["S", "effect", "first"])
tr["stratum"] = np.where(tr["S"] == 4, "S=4", np.where(tr["S"] == 0, "S=0", "S=1-3"))


def by_stratum(t):
    return {**t.groupby("stratum")["effect"].mean().round(4).to_dict(),
            "S<4": round(t.loc[t["S"] < 4, "effect"].mean(), 4),
            "pooled": round(t["effect"].mean(), 4)}


# Main estimand: each user's FIRST exposed view. No click can happen before it,
# so its composition is the same in both arms. Later events are not: clicks
# chain into more views, so the event mix differs between arms.
truth = {"first_exposed_view_effect_on_hit_1h": by_stratum(tr[tr["first"]]),
         "all_exposed_views_effect_on_hit_1h": by_stratum(tr),
    "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}}

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(parents=True, exist_ok=True)
ev.to_csv(out / "events.csv", index=False)
users.to_csv(out / "users.csv", index=False)
(out / "truth.json").write_text(json.dumps(truth, indent=2))
print(f"{len(ev):,} events, {ev['userid'].nunique():,} users, {n_art:,} articles; "
      f"S distribution over articles: {pd.Series(S).value_counts().sort_index().to_dict()}")
print(json.dumps(truth["first_exposed_view_effect_on_hit_1h"]))
