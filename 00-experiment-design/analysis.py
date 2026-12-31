import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from scipy.stats import chi2_contingency, norm

    DATA_DIR        = Path(__file__).parent / 'data'
    FIG_DIR         = Path(__file__).parent / 'figures'
    TREATMENT_CHARS = set('0245bdef')
    ALPHA, POWER    = 0.05, 0.80
    Z               = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    LIFTS           = [0.10, 0.20, 0.35]
    WINDOW_DAYS     = 14          # Read More: planned test length, also the window for the baseline metric
    return (ALPHA, DATA_DIR, FIG_DIR, LIFTS, POWER, TREATMENT_CHARS, WINDOW_DAYS, Z,
            chi2_contingency, norm, np, pd)


@app.cell
def _(ALPHA, POWER, Z, norm, np):
    def n_binary(p0, lift):
        """users per group for a binary outcome (Evan Miller's formula):
        p0(1-p0) under the null, p0(1-p0) + p1(1-p1) under the alternative"""
        p1 = p0 * (1 + lift)
        v0, v1 = p0 * (1 - p0), p1 * (1 - p1)
        return int(np.ceil((norm.ppf(1 - ALPHA / 2) * np.sqrt(2 * v0)
                            + norm.ppf(POWER) * np.sqrt(v0 + v1)) ** 2 / (p1 - p0) ** 2))

    def n_baseline(mean, sd, lift):
        """users per group from the baseline variance, same variance in both arms"""
        return int(np.ceil(2 * Z ** 2 * sd ** 2 / (mean * lift) ** 2))

    def mde_rel(mean, sd, n):
        """relative minimum detectable effect with n users per group"""
        return Z * sd * np.sqrt(2 / n) / mean
    return mde_rel, n_baseline, n_binary


@app.cell
def _(DATA_DIR, TREATMENT_CHARS, pd):
    # ---------------------------------------------------------------- Read More baseline
    views = pd.read_csv(DATA_DIR / 'baseline_views.csv', parse_dates=['date'])
    users = pd.read_csv(DATA_DIR / 'users.csv', parse_dates=['created_at'])
    views['group'] = views['userId'].apply(lambda x: 'treatment' if x[-1] in TREATMENT_CHARS else 'control')

    daily = (views.groupby('date')
             .agg(readers=('userId', 'nunique'), views=('userId', 'size'), rm_views=('from_read_more', 'sum')))
    daily['rm_readers'] = views[views['from_read_more']].groupby('date')['userId'].nunique()
    daily['rm_reader_share'] = daily['rm_readers'] / daily['readers']
    daily['rm_view_share'] = daily['rm_views'] / daily['views']
    print(daily.round(4))
    return daily, users, views


@app.cell
def _(chi2_contingency, pd, users, views):
    # Would the ID-tail split be balanced on account age? (registration gap to the first baseline day)
    _start = views['date'].min()
    _u = views.drop_duplicates('userId')[['userId', 'group']].merge(users, on='userId')
    _gap = (_start - _u['created_at']).dt.days
    _u['register_gap'] = pd.cut(_gap, [-10**6, 0, 7, 30, 90, 180, 365, 730, 1095, 10**6],
                                labels=['new', '1-7 days', '7-30 days', '30-90 days', '90-180 days',
                                        '180-365 days', '1-2 years', '2-3 years', '3+ years'])
    age_table = pd.crosstab(_u['register_gap'], _u['group'])
    print(pd.concat([age_table, pd.crosstab(_u['register_gap'], _u['group'], normalize='columns').round(3)],
                    axis=1, keys=['n', 'share']))
    _chi2, _p, _, _ = chi2_contingency(age_table)
    print(f'account age by group: Chi2 = {_chi2:.2f}, p = {_p:.3f}')
    return (age_table,)


@app.cell
def _(WINDOW_DAYS, pd, views):
    # Primary metric over a test-length window: share of each user's views that came from Read More.
    # Triggered version: users who saw the block at least once; denominator = views that reached the end.
    _w = views[views['date'] < views['date'].min() + pd.Timedelta(days=WINDOW_DAYS)]
    user_m = (_w.groupby(['userId', 'group'])
              .agg(n_views=('from_read_more', 'size'), n_rm=('from_read_more', 'sum'),
                   n_end=('reach_page_end', 'sum'))
              .reset_index())
    user_m['rm_share'] = user_m['n_rm'] / user_m['n_views']
    trig = user_m[user_m['n_end'] > 0].copy()
    trig['rm_per_exposure'] = (trig['n_rm'] / trig['n_end']).clip(upper=1)
    print(user_m.groupby('group')['rm_share'].agg(['mean', 'std', 'count']).round(4))
    print(trig.groupby('group')['rm_per_exposure'].agg(['mean', 'std', 'count']).round(4))

    # accrual of unique users, vs the first week's daily rate times the number of days
    _days = sorted(views['date'].unique())
    rm_accrual = pd.DataFrame({'day': range(1, len(_days) + 1),
                               'unique_users': [views.loc[views['date'] <= d, 'userId'].nunique() for d in _days]})
    rm_accrual['linear_from_week1'] = rm_accrual['unique_users'].iloc[6] / 7 * rm_accrual['day']
    return rm_accrual, trig, user_m


@app.cell
def _(DATA_DIR, pd):
    # ---------------------------------------------------------------- price test baseline
    # paywall viewers from the same month a year earlier, all at 4.99, with 12 months of revenue
    paywall = pd.read_csv(DATA_DIR / 'baseline_paywall.csv', parse_dates=['first_view'])
    paywall['buy_1m'] = (paywall['plan'] == '1m').astype(int)
    paywall['buy_12m'] = (paywall['plan'] == '12m').astype(int)
    print(paywall[['buy_1m', 'buy_12m', 'revenue_12m']].agg(['mean', 'std']).round(4))
    print(paywall.groupby('platform')['revenue_12m'].agg(['mean', 'std', 'size']).round(3))
    # how much of the revenue variance would stratifying on platform remove?
    _between = paywall.groupby('platform')['revenue_12m'].transform('mean').var()
    platform_r2 = _between / paywall['revenue_12m'].var()
    print(f'share of revenue variance explained by platform: {platform_r2:.4f}')
    viewers_per_day = paywall.groupby(paywall['first_view'].dt.date).size().mean()
    print(f'new paywall viewers per day: {viewers_per_day:.0f}')
    return paywall, platform_r2, viewers_per_day


@app.cell
def _(LIFTS, n_baseline, n_binary, pd, paywall, trig, user_m):
    # ---------------------------------------------------------------- sample size
    # binary bound: only for metrics bounded in [0, 1]; baseline variance: every metric
    _rm = user_m.loc[user_m['group'] == 'control', 'rm_share']
    _tr = trig.loc[trig['group'] == 'control', 'rm_per_exposure']
    _metrics = [
        ('Read More', 'Read More share (primary)', _rm.mean(), user_m['rm_share'].std(), True),
        ('Read More', 'clicks per exposure (triggered)', _tr.mean(), trig['rm_per_exposure'].std(), True),
        ('Price', '12-month revenue per viewer (primary)', paywall['revenue_12m'].mean(), paywall['revenue_12m'].std(), False),
        ('Price', 'monthly plan purchase', paywall['buy_1m'].mean(), paywall['buy_1m'].std(), True),
    ]
    _rows = []
    for _test, _name, _m, _sd, _bounded in _metrics:
        for lift in LIFTS:
            _rows.append({'test': _test, 'metric': _name, 'baseline': _m, 'sd': _sd, 'lift': lift,
                          'n_baseline_variance': n_baseline(_m, _sd, lift),
                          'n_binary_bound': n_binary(_m, lift) if _bounded else None})
    sample_size = pd.DataFrame(_rows)
    with pd.option_context('display.width', 220):
        print(sample_size.round(4))
    return (sample_size,)


@app.cell
def _(mde_rel, pd, paywall, rm_accrual, user_m, viewers_per_day):
    # ---------------------------------------------------------------- duration -> MDE
    # Read More: users accrue from the observed curve (returning readers count once).
    # Price: each viewer enters once, at their first paywall view, so viewers accrue linearly.
    _rows = []
    for _d in [7, 14, 21, 28]:
        _n_rm = rm_accrual.loc[rm_accrual['day'] == _d, 'unique_users'].iloc[0] / 2
        _n_pw = viewers_per_day * _d / 2
        _rows.append({'days': _d,
                      'rm_users_per_group': int(_n_rm),
                      'rm_share_mde': mde_rel(user_m['rm_share'].mean(), user_m['rm_share'].std(), _n_rm),
                      'price_viewers_per_group': int(_n_pw),
                      'revenue_mde': mde_rel(paywall['revenue_12m'].mean(), paywall['revenue_12m'].std(), _n_pw),
                      'monthly_purchase_mde': mde_rel(paywall['buy_1m'].mean(), paywall['buy_1m'].std(), _n_pw)})
    mde_table = pd.DataFrame(_rows)
    print(mde_table.round(4))
    return (mde_table,)


@app.cell
def _(Z, np, pd, paywall, rm_accrual, user_m, viewers_per_day):
    # ---------------------------------------------------------------- mid-test variance check
    # Pre-specified rule: at day 7, compute the POOLED variance of the primary metric (both arms
    # together, no split by arm, no effect estimate). Re-solve the users needed for the target
    # effect; if the planned length no longer gets there, extend by whole weeks, up to 28 days.
    # The tolerance below is how much the pooled SD can exceed the baseline SD before that happens.
    def sd_tolerance(mean, sd, target_lift, n_planned):
        n_needed = 2 * Z ** 2 * sd ** 2 / (mean * target_lift) ** 2
        return np.sqrt(n_planned / n_needed)

    _rm_n14 = rm_accrual.loc[rm_accrual['day'] == 14, 'unique_users'].iloc[0] / 2
    monitoring = pd.DataFrame([
        {'test': 'Read More', 'planned_days': 14, 'target_lift': 0.20,
         'sd_can_grow_by': sd_tolerance(user_m['rm_share'].mean(), user_m['rm_share'].std(), 0.20, _rm_n14)},
        {'test': 'Price', 'planned_days': 28, 'target_lift': 0.10,
         'sd_can_grow_by': sd_tolerance(paywall['revenue_12m'].mean(), paywall['revenue_12m'].std(), 0.10,
                                        viewers_per_day * 28 / 2)}])
    print(monitoring.round(3))
    return (monitoring,)


@app.cell
def _(FIG_DIR, mde_table, rm_accrual):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(exist_ok=True)
    INK, MUTED, BLUE, ORANGE, GREEN = '#1f2328', '#656d76', '#2f6fdb', '#d9622b', '#1a7f5a'
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9))

    ax.plot(rm_accrual['day'], rm_accrual['unique_users'] / 1000, color=BLUE, lw=2, label='unique users so far')
    ax.plot(rm_accrual['day'], rm_accrual['linear_from_week1'] / 1000, color=ORANGE, lw=1.5, ls='--',
            label="week 1's daily rate × days")
    ax.set_xlabel('days', color=INK)
    ax.set_ylabel('users, thousands', color=INK)
    ax.set_title('Read More: returning readers count once', loc='left', color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc='upper left')

    bx.plot(mde_table['days'], mde_table['rm_share_mde'] * 100, color=BLUE, lw=2, marker='o', ms=4,
            label='Read More share')
    bx.plot(mde_table['days'], mde_table['revenue_mde'] * 100, color=GREEN, lw=2, marker='o', ms=4,
            label='12-month revenue per viewer')
    bx.plot(mde_table['days'], mde_table['monthly_purchase_mde'] * 100, color=GREEN, lw=1.5, ls='--',
            marker='o', ms=3, label='monthly plan purchase')
    bx.set_xticks(mde_table['days'])
    bx.set_xlabel('test length, days', color=INK)
    bx.set_ylabel('minimum detectable effect (%)', color=INK)
    bx.set_title('What each test length can detect', loc='left', color=INK, fontsize=11)
    bx.legend(frameon=False, fontsize=8.5, loc='upper right')
    for _ax in (ax, bx):
        _ax.set_ylim(bottom=0)
        for _sp in ['top', 'right']:
            _ax.spines[_sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'duration_and_mde.png', dpi=160)
    print('figure written')
    return


if __name__ == "__main__":
    app.run()
