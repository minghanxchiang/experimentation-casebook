import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from linearmodels.iv import IV2SLS
    from scipy.stats import chi2_contingency

    DATA_DIR = Path(__file__).parent / 'data'
    FIG_DIR  = Path(__file__).parent / 'figures'
    MONTHS   = 12
    PLAN_RENAME = {'monthly_499': '4.99', 'monthly_599': '5.99', 'annual_2999': '12m'}
    return (DATA_DIR, FIG_DIR, IV2SLS, MONTHS, PLAN_RENAME, chi2_contingency, json, np, pd, smf)


@app.cell
def _(DATA_DIR, PLAN_RENAME, pd):
    viewers   = pd.read_csv(DATA_DIR / 'viewers.csv')
    purchases = pd.read_csv(DATA_DIR / 'purchases.csv')
    first_purchase = purchases[purchases['month'] == 0].copy()
    first_purchase['plan_rename'] = first_purchase['productId'].map(PLAN_RENAME)
    working_sample = first_purchase.merge(viewers, on='userId', how='left')
    return first_purchase, purchases, viewers, working_sample


@app.cell
def _(pd, working_sample):
    # Checking for compliance: assigned arm vs the product actually bought
    print(pd.crosstab(working_sample['productId'], working_sample['treatment']))
    _m = working_sample[working_sample['plan_rename'].isin(['4.99', '5.99'])]
    compliance = {'treatment buying 4.99': (_m['treatment'] & (_m['plan_rename'] == '4.99')).sum()
                  / _m['treatment'].sum(),
                  'control buying 5.99': (~_m['treatment'] & (_m['plan_rename'] == '5.99')).sum()
                  / (~_m['treatment']).sum()}
    print({k: round(v, 4) for k, v in compliance.items()})
    return (compliance,)


@app.cell
def _(chi2_contingency, pd, viewers, working_sample):
    # Balance: randomisation among viewers, and the payer comparison the original analysis made
    _chi2, _p, _, _ = chi2_contingency(pd.crosstab(viewers['platform'], viewers['treatment']))
    print(f'viewers, platform by arm: Chi2 = {_chi2:.3f}, p = {_p:.3f}')
    _pop = working_sample[working_sample['plan_rename'].isin(['4.99', '5.99'])]
    print(pd.crosstab(_pop['plan_rename'], _pop['platform'], normalize='index').round(3))
    _chi2, _p, _, _ = chi2_contingency(pd.crosstab(_pop['plan_rename'], _pop['platform']))
    print(f'4.99 vs 5.99 payers, platform: Chi2 = {_chi2:.3f}, p = {_p:.3f}')
    # Remark (from the original analysis): however similar the two payer groups look on
    # observables, 4.99 payers always include people with a lower willingness to pay.
    return


@app.cell
def _(pd, smf, viewers, working_sample):
    # Results on selecting plan: every viewer, so this is a clean ITT
    plsele = viewers.merge(working_sample[['userId', 'plan_rename']], on='userId', how='left')
    plsele['purchase'] = plsele['plan_rename'].map({'4.99': '1m', '5.99': '1m', '12m': '12m'}).fillna('free')
    print(pd.crosstab(plsele['purchase'], plsele['treatment'], normalize='columns').round(4))
    plsele['buy_1m'] = (plsele['purchase'] == '1m').astype(int)
    plsele['buy_12m'] = (plsele['purchase'] == '12m').astype(int)
    plan_itt = {y: smf.ols(f'{y} ~ treatment', data=plsele).fit(cov_type='HC1')
                for y in ['buy_1m', 'buy_12m']}
    for _y, _m in plan_itt.items():
        print(_y, round(_m.params['treatment[T.True]'], 4), round(_m.bse['treatment[T.True]'], 4))
    return plan_itt, plsele


@app.cell
def _(MONTHS, purchases, working_sample):
    # Monthly paid retention of monthly-plan payers: month i = paid in month i after the first purchase
    pc_by_month = (purchases.pivot_table(values='productId', index='userId', columns='month',
                                         aggfunc='first', fill_value=False))
    temp = working_sample[working_sample['plan_rename'].isin(['4.99', '5.99'])].merge(
        pc_by_month.reset_index(), how='left', on='userId')
    for _i in range(MONTHS):
        temp[_i] = ~(temp[_i] == False)
    month_columns = list(range(1, MONTHS))
    group_fractions = temp.groupby('plan_rename')[month_columns].mean()
    print(group_fractions.round(3))
    return group_fractions, month_columns, pc_by_month, temp


@app.cell
def _(IV2SLS, month_columns, pd, temp):
    # Original analysis: per month, IV of retention on the plan paid, instrumented by the assigned arm.
    # IV fixes the non-compliance. It cannot fix selection: the sample is payers only.
    _t = temp.copy()
    _t['const'] = 1
    _t['paid_599'] = (_t['plan_rename'] == '5.99').astype(int)
    _t['treatment'] = _t['treatment'].astype(int)
    _rows = []
    for _i in month_columns:
        _iv = IV2SLS(_t[_i].astype(int), _t['const'], _t['paid_599'], _t['treatment']).fit(cov_type='robust')
        _ols = IV2SLS(_t[_i].astype(int), _t[['const', 'paid_599']], None, None).fit(cov_type='robust')
        _rows.append({'month': _i, 'ols': _ols.params['paid_599'], 'ols_se': _ols.std_errors['paid_599'],
                      'iv': _iv.params['paid_599'], 'iv_se': _iv.std_errors['paid_599']})
    payer_comparison = pd.DataFrame(_rows)
    print(payer_comparison.round(4))
    return (payer_comparison,)


@app.cell
def _(IV2SLS, month_columns, pc_by_month, pd, plsele):
    # Results on retention over ALL viewers (ITT): the same monthly table, but every viewer
    # stays in the sample. Non-buyers are not missing: they are "not paying" in every month.
    itt = plsele.merge(pc_by_month.reset_index(), how='left', on='userId')
    itt[month_columns] = itt[month_columns].fillna(False)
    for i in month_columns:
      itt[i] = ~(itt[i] == False)
    # annual subscribers paid once and stay subscribed for the whole year
    itt.loc[itt['purchase'] == '12m', month_columns] = True

    itt['const'] = 1
    exog = itt['const']
    endog = itt['view_599']
    instr = itt['treatment'].astype(int)

    CI_and_ITT, coe_and_ITT = [], []
    CI_and_IV, coe_and_IV = [], []

    for i in month_columns:
      dep = itt[i].astype(int)
      itt1 = IV2SLS(dep, itt[['const']].assign(treatment=instr), None, None).fit(cov_type="robust")
      coe_and_ITT.append(itt1.params['treatment'])
      CI_and_ITT.append(list(itt1.conf_int().loc['treatment']))
      iv1 = IV2SLS(dep, exog, endog, instr).fit(cov_type="robust")
      coe_and_IV.append(iv1.params['view_599'])
      CI_and_IV.append(list(iv1.conf_int().loc['view_599']))

    viewer_comparison = pd.DataFrame({'month': month_columns,
                                      'itt': coe_and_ITT,
                                      'itt_lower': [c[0] for c in CI_and_ITT],
                                      'itt_upper': [c[1] for c in CI_and_ITT],
                                      'iv': coe_and_IV,
                                      'iv_lower': [c[0] for c in CI_and_IV],
                                      'iv_upper': [c[1] for c in CI_and_IV]})
    print(itt.groupby('treatment')[month_columns].mean().round(4))
    print(viewer_comparison.round(4))
    return (viewer_comparison,)


@app.cell
def _(MONTHS, plsele, purchases, smf):
    # Extension: revenue over 12 months per VIEWER. No conditioning on paying, so the
    # comparison stays randomised and prices in conversion, plan mix and retention together.
    _rev = (purchases[purchases['month'] < MONTHS].groupby('userId')['amount'].sum()
            .rename('revenue_12m').reset_index())
    rev = plsele.merge(_rev, on='userId', how='left').fillna({'revenue_12m': 0.0})
    revenue_itt = smf.ols('revenue_12m ~ treatment', data=rev).fit(cov_type='HC1')
    print(rev.groupby('treatment')['revenue_12m'].mean().round(4))
    print(revenue_itt.summary().tables[1])
    return (revenue_itt,)


@app.cell
def _(DATA_DIR, FIG_DIR, group_fractions, json, payer_comparison, plan_itt, revenue_itt, viewer_comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(exist_ok=True)
    INK, MUTED, BLUE, ORANGE = '#1f2328', '#656d76', '#2f6fdb', '#d9622b'
    truth = json.loads((DATA_DIR / 'truth.json').read_text())
    _m = payer_comparison['month']
    _true = [truth['retention_effect_always_buyers_by_month'][str(m)] for m in _m]

    # left: retention levels; right: the same comparison as differences
    _a0 = [truth['retention_always_buyers_at_499'][str(m)] for m in _m]
    _a1 = [truth['retention_always_buyers_at_599'][str(m)] for m in _m]
    _lv = group_fractions.loc[:, list(_m)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9))
    ax.plot(_m, _lv.loc['5.99'], color=BLUE, lw=2, marker='o', ms=4, label='5.99 payers')
    ax.plot(_m, _lv.loc['4.99'], color=ORANGE, lw=2, marker='o', ms=4, label='4.99 payers')
    ax.plot(_m, _a1, color=BLUE, lw=1.5, ls='--', label='always-buyers at 5.99 *')
    ax.plot(_m, _a0, color=ORANGE, lw=1.5, ls='--', label='always-buyers at 4.99 *')
    ax.set_ylabel('share still paying', color=INK)
    ax.set_title('Retention of each group', loc='left', color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')

    bx.axhline(0, color=MUTED, lw=1)
    bx.errorbar(_m, payer_comparison['iv'], yerr=1.96 * payer_comparison['iv_se'], fmt='o', ms=5,
                color=BLUE, elinewidth=1.5, capsize=0, label='5.99 payers − 4.99 payers (IV, 95% CI)')
    bx.plot(_m, _true, color=INK, lw=2, ls='--', label='always-buyers: at 5.99 − at 4.99 *')
    bx.set_ylabel('difference in share still paying', color=INK)
    bx.set_title('5.99 minus 4.99', loc='left', color=INK, fontsize=11)
    bx.set_ylim(top=bx.get_ylim()[1] + 0.025)
    bx.legend(frameon=False, fontsize=8.5, loc='upper left')
    for _ax in (ax, bx):
        _ax.set_xlabel('months after first purchase', color=INK)
        for _s in ['top', 'right']:
            _ax.spines[_s].set_visible(False)
    fig.text(0.01, 0.01, '* known only in the simulation: the same people under both prices',
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / 'retention_payers.png', dpi=160)

    # active subscribers per viewer, by month: ITT and IV over all viewers
    _vc = viewer_comparison
    _ti = [truth['itt_active_by_month'][str(m)] for m in _vc['month']]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.axhline(0, color=MUTED, lw=1)
    ax.plot(_vc['month'], _vc['itt'] * 100, color=BLUE, lw=2, marker='o', ms=4, label='ITT (assigned arm), 95% CI')
    ax.fill_between(_vc['month'], _vc['itt_lower'] * 100, _vc['itt_upper'] * 100, color=BLUE, alpha=0.15, lw=0)
    ax.plot(_vc['month'], _vc['iv'] * 100, color=ORANGE, lw=1.5, marker='o', ms=3, label='IV (saw 5.99, instrumented by arm)')
    ax.plot(_vc['month'], [t * 100 for t in _ti], color=INK, lw=2, ls='--', label='true effect *')
    ax.set_xlabel('months after first view', color=INK)
    ax.set_ylabel('pp of viewers subscribed', color=INK)
    ax.set_title('Subscribers per viewer, 5.99 minus 4.99', loc='left', color=INK, fontsize=12)
    for _s in ['top', 'right']:
        ax.spines[_s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.text(0.01, 0.01, '* known only in the simulation', fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / 'subscribers_per_viewer.png', dpi=160)

    _itt = truth['itt_if_full_compliance']
    _rows = [('monthly plan purchase (pp)', plan_itt['buy_1m'], 100, _itt['monthly_purchase'] * 100),
             ('annual plan purchase (pp)', plan_itt['buy_12m'], 100, _itt['annual_purchase'] * 100),
             ('12-month revenue per viewer ($)', revenue_itt, 1, _itt['revenue_12m_per_viewer'])]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.4))
    for ax, (_lab, _mod, _k, _tv) in zip(axes, _rows):
        _c, _se = _mod.params['treatment[T.True]'] * _k, _mod.bse['treatment[T.True]'] * _k
        ax.axvline(0, color=MUTED, lw=1)
        ax.errorbar([_c], [0], xerr=[1.96 * _se], fmt='o', ms=6, color=BLUE, elinewidth=2, capsize=0)
        ax.scatter([_tv], [0], marker='|', s=300, color=INK, lw=2.5, zorder=3)
        ax.set_yticks([])
        ax.set_title(_lab, fontsize=10, color=INK)
        for _s in ['top', 'right', 'left']:
            ax.spines[_s].set_visible(False)
    fig.suptitle('ITT among all viewers (dot: estimate, 95% CI; bar: truth)', x=0.01, ha='left',
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'itt_viewers.png', dpi=160)
    print('figures written to', FIG_DIR)
    return


if __name__ == "__main__":
    app.run()
