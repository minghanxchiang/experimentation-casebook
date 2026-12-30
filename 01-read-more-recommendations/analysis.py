import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import json
    from functools import reduce
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import chi2_contingency, chisquare

    DATA_DIR         = Path(__file__).parent / 'data'
    FIG_DIR          = Path(__file__).parent / 'figures'
    EXPERIMENT_START = pd.Timestamp('2026-01-29 02:00:00')
    EXPERIMENT_END   = pd.Timestamp('2026-02-28 02:00:00')
    TREATMENT_CHARS  = set('0245bdef')
    WINDOW_1H        = pd.Timedelta(hours=1)
    RM_EVENT         = 'serve_read_more_list'

    # pre-specified covariates: signup channels and account age predict activity
    CONTROL_COLS    = ['is_email_notification', 'is_search', 'is_new_account']
    CONTROLS        = ' + '.join(CONTROL_COLS)
    OUTCOME_METRICS = ['hit_rate', 'avg_read_per_event', 'avg_read_rate_per_event',
                       'rec_exposure_rate', 'unique_note_count']
    return (CONTROLS, CONTROL_COLS, DATA_DIR, EXPERIMENT_END, EXPERIMENT_START, FIG_DIR,
            OUTCOME_METRICS, RM_EVENT, TREATMENT_CHARS, WINDOW_1H, chi2_contingency,
            chisquare, json, np, pd, reduce, smf)


@app.cell
def _(TREATMENT_CHARS, json, pd, reduce, smf):
    def assign_group(uid):
        """treatment / control by the last character of the userId"""
        return 'treatment' if str(uid)[-1].lower() in TREATMENT_CHARS else 'control'

    def event_parser(df, event_name):
        """pick one event from the log and parse its JSON value column"""
        temp = df[df['event'] == event_name].copy()
        temp['parsed'] = (temp['value'].str.extract('({.*})')[0]
                          .apply(lambda x: json.loads(x) if pd.notna(x) else {}))
        return pd.concat(
            [temp[['time_stamp', 'date']].reset_index(drop=True),
             pd.json_normalize(temp['parsed']).reset_index(drop=True)],
            axis=1)

    def compute_rec_metrics(rm_df, read_notes_col='read_notes',
                            rec_col='recommended_note_list'):
        """
        Recommendation metrics, event level -> user level.
        rm_df needs userId, group, rec_col (list), read_notes_col (set).
        Returns (df_with_hit_cols, method1, method2, method2_prime, method3)
        """
        df = rm_df.copy()
        df['hit'] = df.apply(
            lambda x: int(bool(set(x[rec_col]) & x[read_notes_col])), axis=1)
        df['read_count'] = df.apply(
            lambda x: len(set(x[rec_col]) & x[read_notes_col]), axis=1)
        df['ave_click_rate'] = df.apply(
            lambda x: (len(set(x[rec_col]) & x[read_notes_col]) / len(x[rec_col])
                       if len(x[rec_col]) > 0 else 0), axis=1)

        method1       = df.groupby('userId')['hit'].mean().reset_index(name='hit_rate')
        method2       = df.groupby('userId')['read_count'].mean().reset_index(name='avg_read_per_event')
        method2_prime = (df.groupby('userId')['ave_click_rate']
                           .mean().reset_index(name='avg_read_rate_per_event'))

        all_rec = (df.groupby('userId')[rec_col]
                     .apply(lambda lists: set(n for l in lists for n in l))
                     .reset_index(name='all_rec_notes'))
        all_read = (df.groupby('userId')[read_notes_col]
                      .apply(lambda sets: set.union(*sets) if len(sets) > 0 else set())
                      .reset_index(name='all_read'))
        all_rec = all_rec.merge(all_read, on='userId', how='left')
        all_rec['all_read'] = all_rec['all_read'].apply(
            lambda x: x if isinstance(x, set) else set())
        all_rec['rec_exposure_rate'] = all_rec.apply(
            lambda x: (len(x['all_rec_notes'] & x['all_read']) / len(x['all_rec_notes'])
                       if len(x['all_rec_notes']) > 0 else 0), axis=1)
        method3 = all_rec[['userId', 'rec_exposure_rate']]

        return df, method1, method2, method2_prime, method3

    def assemble_user_metrics(rm_df, method1, method2, method2_prime, method3,
                              read_notes_col, controls_df, CONTROL_COLS):
        """merge all user-level metrics; group comes from rm_df"""
        rm_count = (rm_df.groupby(['userId', 'group'])
                         .size().reset_index(name='rm_event_count'))
        rc2 = (rm_df.groupby('userId')[read_notes_col]
                    .apply(lambda sets: len(set.union(*sets)) if len(sets) > 0 else 0)
                    .reset_index(name='unique_note_count'))
        user_m = reduce(lambda l, r: pd.merge(l, r, on='userId', how='left'),
                        [rm_count, method1, method2, method2_prime, method3, rc2])
        return (user_m
                .merge(controls_df[['userId'] + CONTROL_COLS], on='userId', how='left')
                .fillna(0))

    def run_regressions(df, metrics, controls_str, label, cluster_col=None):
        """OLS of each metric on group + controls; print and return {metric: model}"""
        print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
        models = {}
        for metric in metrics:
            fit_kw = (dict(cov_type='cluster', cov_kwds={'groups': df[cluster_col]})
                      if cluster_col else {})
            m = smf.ols(f'{metric} ~ C(group) + {controls_str}', data=df).fit(**fit_kw)
            models[metric] = m
            print(f'\n=== {metric} ===')
            print(f'N = {int(m.nobs)}, R² = {m.rsquared:.4f}')
            print(m.summary().tables[1])
        return models

    def get_windowed_reads(rm_base, static_df, window_hours):
        """for each rm event, the set of notes read within window_hours after it"""
        window = pd.Timedelta(hours=window_hours)
        cross = (rm_base[['userId', 'time_stamp', 'recommended_note_list', 'noteId']]
                 .merge(
                     static_df[['userId', 'time_stamp', 'noteId']]
                               .rename(columns={'time_stamp': 'read_ts', 'noteId': 'read_noteId'}),
                     on='userId', how='left'))
        cross = cross[
            (cross['read_ts'] >= cross['time_stamp']) &
            (cross['read_ts'] <= cross['time_stamp'] + window)]
        windowed = (cross.groupby(['userId', 'time_stamp'])['read_noteId']
                    .apply(set).reset_index(name='read_notes_w'))
        rm_w = rm_base.merge(windowed, on=['userId', 'time_stamp'], how='left')
        rm_w['read_notes_w'] = rm_w['read_notes_w'].apply(
            lambda x: x if isinstance(x, set) else set())
        return rm_w, cross

    def coef_row(models, metric, spec, level):
        """one row of the specification table from a fitted model"""
        m = models[metric]
        term = 'C(group)[T.treatment]'
        return {'spec': spec, 'level': level, 'metric': metric, 'N': int(m.nobs),
                'coef': m.params[term], 'se': m.bse[term], 'p': m.pvalues[term]}

    def run_spec(rm, read_col, spec, controls_df, CONTROL_COLS, CONTROLS, OUTCOME_METRICS):
        """user-level metrics, event-level methods 4/5 and RC1 for one specification"""
        rm, m1, m2, m2p, m3 = compute_rec_metrics(rm, read_notes_col=read_col)
        user_m = assemble_user_metrics(rm, m1, m2, m2p, m3, read_col, controls_df, CONTROL_COLS)
        user = run_regressions(user_m, OUTCOME_METRICS, CONTROLS, f'{spec} - user level')
        rm['read_rate'] = rm['ave_click_rate']
        rm_ev = rm.merge(controls_df[['userId'] + CONTROL_COLS], on='userId', how='left').fillna(0)
        m4 = run_regressions(rm_ev, ['hit'], CONTROLS, f'method 4 ({spec}, cluster SE)', cluster_col='userId')
        first = rm_ev.sort_values('time_stamp').drop_duplicates('userId', keep='first')
        rc1 = run_regressions(first, ['hit'], CONTROLS, f'RC1 ({spec})')
        return [coef_row(user, 'hit_rate', spec, 'user'),
                coef_row(user, 'unique_note_count', spec, 'user'),
                coef_row(m4, 'hit', spec, 'event (cluster)'),
                coef_row(rc1, 'hit', spec, 'first event')]
    return assign_group, event_parser, get_windowed_reads, run_regressions, run_spec


@app.cell
def _(DATA_DIR, RM_EVENT, assign_group, event_parser, pd):
    df_1 = pd.read_csv(DATA_DIR / 'events.csv')
    df_1['time_stamp'] = pd.to_datetime(df_1['time_stamp'])
    event_dfs = {name: event_parser(df_1, name) for name in df_1['event'].unique()}
    for _name in event_dfs:
        event_dfs[_name]['time_stamp'] = pd.to_datetime(event_dfs[_name]['time_stamp'])
    print(f"{len(df_1):,} events; parsed {sum(len(v) for v in event_dfs.values()):,}")

    rm_df = event_dfs[RM_EVENT].copy()
    rm_df['group'] = rm_df['userId'].apply(assign_group)
    user_group = (rm_df.drop_duplicates('userId')[['userId']]
                       .assign(uid_tail=lambda x: x['userId'].str[-1].str.lower(),
                               group=lambda x: x['userId'].apply(assign_group)))
    static_df = event_dfs['user_view_note']
    user_read_notes = (static_df.groupby('userId')['noteId']
                                .apply(set).reset_index(name='read_notes'))
    rm_base = rm_df[['userId', 'time_stamp', 'noteId', 'recommended_note_list', 'group']].copy()
    users = pd.read_csv(DATA_DIR / 'users.csv', parse_dates=['created_at'])
    return event_dfs, rm_base, rm_df, static_df, user_group, user_read_notes, users


@app.cell
def _(chisquare, user_group):
    # sample ratio mismatch check
    _counts = user_group['group'].value_counts()
    print(_counts)
    _obs = [_counts.get('treatment', 0), _counts.get('control', 0)]
    _chi2, _p = chisquare(f_obs=_obs, f_exp=[sum(_obs) / 2] * 2)
    print(f'SRM: Chi2 = {_chi2:.4f}, p = {_p:.4f}')
    srm = {'n_treatment': _obs[0], 'n_control': _obs[1], 'chi2': _chi2, 'p': _p}
    return (srm,)


@app.cell
def _(rm_df, smf):
    # manipulation check: did the algorithm change the lists?
    _rm = rm_df.copy()
    _rm['rec_count'] = _rm['recommended_note_list'].apply(len)
    _rec_df = (_rm.groupby(['userId', 'group'])
               .agg(avg_rec_per_event=('rec_count', 'mean'),
                    unique_rec_count=('recommended_note_list',
                                      lambda ls: len(set(n for l in ls for n in l))))
               .reset_index())
    print(_rec_df.groupby('group')[['avg_rec_per_event', 'unique_rec_count']].mean())
    for _metric in ['avg_rec_per_event', 'unique_rec_count']:
        print(smf.ols(f'{_metric} ~ C(group)', data=_rec_df).fit().summary().tables[1])
    manipulation = _rec_df.groupby('group')[['avg_rec_per_event', 'unique_rec_count']].mean()
    return (manipulation,)


@app.cell
def _(EXPERIMENT_START, chi2_contingency, np, pd, smf, user_group, users):
    # balance on pre-treatment covariates, then build the control variables
    ur = user_group.merge(users, on='userId', how='left')
    ur['is_treatment'] = (ur['group'] == 'treatment').astype(int)
    ur['account_age_days'] = (EXPERIMENT_START - ur['created_at']).dt.days
    _chi2, _p, _, _ = chi2_contingency(pd.crosstab(ur['group'], ur['utm_source']))
    print(pd.crosstab(ur['group'], ur['utm_source'], normalize='index').round(3))
    print(f'UTM source: Chi2 = {_chi2:.4f}, p = {_p:.4f}')
    print(smf.ols('is_treatment ~ C(utm_source) + np.log1p(account_age_days)', data=ur)
          .fit().summary().tables[1])
    controls_df = ur[['userId']].assign(
        is_email_notification=(ur['utm_source'] == 'email-notification').astype(int),
        is_search=(ur['utm_source'] == 'search').astype(int),
        is_new_account=(ur['account_age_days'] < 30).astype(int))
    return (controls_df,)


@app.cell
def _(CONTROLS, CONTROL_COLS, OUTCOME_METRICS, WINDOW_1H, controls_df, event_dfs,
      get_windowed_reads, pd, rm_base, run_spec, static_df, user_read_notes):
    # The same estimators under six definitions of "the user read a recommended note".
    _fix = lambda s: s.apply(lambda x: x if isinstance(x, set) else set())
    _args = (controls_df, CONTROL_COLS, CONTROLS, OUTCOME_METRICS)
    rows = []

    # (1) baseline: any read of a listed note, any time in the experiment
    _rm = rm_base.merge(user_read_notes, on='userId', how='left')
    _rm['read_notes'] = _fix(_rm['read_notes'])
    rows += run_spec(_rm, 'read_notes', '1 baseline', *_args)

    # (2) 1h window after the rm event
    _rm_w, _ = get_windowed_reads(rm_base, static_df, 1)
    rows += run_spec(_rm_w, 'read_notes_w', '2 window 1h', *_args)

    # (3) page-bottom: keep rm events whose note the user scrolled to the end of
    _pe_df = event_dfs['user_reach_page_end']
    _pe_notes = _pe_df.groupby('userId')['noteId'].apply(set).reset_index(name='pageend_notes')
    _rm = rm_base.merge(_pe_notes, on='userId', how='left').merge(user_read_notes, on='userId', how='left')
    _rm['pageend_notes'], _rm['read_notes'] = _fix(_rm['pageend_notes']), _fix(_rm['read_notes'])
    _rm = _rm[_rm.apply(lambda x: x['noteId'] in x['pageend_notes'], axis=1)].copy()
    rows += run_spec(_rm, 'read_notes', '3 page-bottom', *_args)

    # (4) UTM only: count only reads that arrived with utm_medium == 'rec'
    rec_static_df = static_df[static_df['utm.utm_medium'] == 'rec'].copy()
    _rec_reads = rec_static_df.groupby('userId')['noteId'].apply(set).reset_index(name='read_notes')
    _rm = rm_base.merge(_rec_reads, on='userId', how='left')
    _rm['read_notes'] = _fix(_rm['read_notes'])
    rows += run_spec(_rm, 'read_notes', '4 UTM only', *_args)

    # (5) strict: page end on the current note within 1h AND a rec-UTM read within 1h
    _pe_cross = (rm_base[['userId', 'time_stamp', 'noteId']]
                 .merge(_pe_df[['userId', 'time_stamp', 'noteId']]
                        .rename(columns={'time_stamp': 'pageend_ts', 'noteId': 'pageend_noteId'}),
                        on='userId', how='left'))
    _pe_cross = _pe_cross[(_pe_cross['noteId'] == _pe_cross['pageend_noteId']) &
                          (_pe_cross['pageend_ts'] >= _pe_cross['time_stamp']) &
                          (_pe_cross['pageend_ts'] <= _pe_cross['time_stamp'] + WINDOW_1H)]
    _has_pe = _pe_cross[['userId', 'time_stamp']].drop_duplicates().assign(has_pageend=1)
    _rec_cross = (rm_base[['userId', 'time_stamp']]
                  .merge(rec_static_df[['userId', 'time_stamp', 'noteId']]
                         .rename(columns={'time_stamp': 'read_ts', 'noteId': 'read_noteId'}),
                         on='userId', how='left'))
    _rec_cross = _rec_cross[(_rec_cross['read_ts'] >= _rec_cross['time_stamp']) &
                            (_rec_cross['read_ts'] <= _rec_cross['time_stamp'] + WINDOW_1H)]
    _windowed_rec = (_rec_cross.groupby(['userId', 'time_stamp'])['read_noteId']
                     .apply(set).reset_index(name='rec_read_notes_w'))
    _rm = (rm_base.merge(_has_pe, on=['userId', 'time_stamp'], how='left')
                  .merge(_windowed_rec, on=['userId', 'time_stamp'], how='left'))
    _rm['rec_read_notes_w'] = _fix(_rm['rec_read_notes_w'])
    _rm = _rm[_rm['has_pageend'] == 1].copy()
    rows += run_spec(_rm, 'rec_read_notes_w', '5 strict: UTM + page-bottom + 1h', *_args)

    spec_table = pd.DataFrame(rows)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4f}'.format):
        print(spec_table)
    return rec_static_df, spec_table


@app.cell
def _(CONTROLS, CONTROL_COLS, controls_df, rec_static_df, run_regressions, static_df, user_group):
    # breadth of discovery, over all users in the experiment
    _all = user_group.copy()
    _all['has_rec_read'] = _all['userId'].isin(rec_static_df['userId']).astype(int)
    _all = _all.merge(static_df.groupby('userId')['noteId'].nunique()
                      .rename('static_unique_count'), on='userId', how='left')
    _all = _all.merge(controls_df[['userId'] + CONTROL_COLS], on='userId', how='left').fillna(0)
    breadth = run_regressions(_all, ['has_rec_read', 'static_unique_count'], CONTROLS, 'breadth')
    return (breadth,)


@app.cell
def _(CONTROLS, CONTROL_COLS, controls_df, pd, rm_base, smf, static_df, event_dfs):
    # ------------------------------------------------------------------
    # Hit estimates on exposed "view -> RM -> page-end" pairs.
    #   anchor  : nearest view of the same note within +-60s of the RM
    #   exposed : page-end on the same note after the anchor and before the
    #             user's next view (any note)
    #   hit_1h  : rec-UTM view of a listed note within 1h of the anchor
    # ------------------------------------------------------------------
    _key = ['userId', 'noteId', 'time_stamp']
    _sv = (static_df[_key + ['utm.utm_medium']].dropna(subset=_key)
           .drop_duplicates(_key).sort_values('time_stamp'))
    _pe = (event_dfs['user_reach_page_end'][_key].dropna().drop_duplicates()
           .rename(columns={'time_stamp': 'pe_ts'}).sort_values('pe_ts'))
    _rm = rm_base.drop_duplicates(_key).copy()
    _rm['n_rec'] = _rm['recommended_note_list'].apply(len)
    _rm['pair_id'] = range(len(_rm))
    _rm = pd.merge_asof(_rm.sort_values('time_stamp'),
                        _sv[_key].rename(columns={'time_stamp': 'view_ts'}),
                        left_on='time_stamp', right_on='view_ts', by=['userId', 'noteId'],
                        direction='nearest', tolerance=pd.Timedelta('60s'))
    _rm['anchor'] = _rm['view_ts'].fillna(_rm['time_stamp'])
    _rm = _rm.sort_values('anchor')
    _rm['anchor_eps'] = _rm['anchor'] + pd.Timedelta('1ms')
    _rm = pd.merge_asof(_rm, _sv[['userId', 'time_stamp']].rename(columns={'time_stamp': 'next_view_ts'}),
                        left_on='anchor_eps', right_on='next_view_ts', by='userId', direction='forward')
    _rm = pd.merge_asof(_rm, _pe, left_on='anchor', right_on='pe_ts',
                        by=['userId', 'noteId'], direction='forward')
    _rm['exposed'] = (_rm['pe_ts'].notna() &
                      (_rm['next_view_ts'].isna() | (_rm['pe_ts'] < _rm['next_view_ts']))).astype(int)

    _rec = (_sv[_sv['utm.utm_medium'] == 'rec'][['userId', 'noteId', 'time_stamp']]
            .rename(columns={'noteId': 'rec_note', 'time_stamp': 'read_ts'}))
    _ex = (_rm.loc[_rm['exposed'] == 1, ['pair_id', 'userId', 'anchor', 'recommended_note_list']]
           .explode('recommended_note_list').dropna(subset=['recommended_note_list'])
           .rename(columns={'recommended_note_list': 'rec_note'}))
    _h = _ex.merge(_rec, on=['userId', 'rec_note'])
    _h['dt'] = (_h['read_ts'] - _h['anchor']).dt.total_seconds()
    _hit_1h = set(_h.loc[(_h['dt'] >= 0) & (_h['dt'] <= 3600), 'pair_id'])

    exposed_pairs = _rm[_rm['exposed'] == 1].copy()
    exposed_pairs['hit_1h'] = exposed_pairs['pair_id'].isin(_hit_1h).astype(int)
    exposed_pairs = (exposed_pairs.merge(controls_df[['userId'] + CONTROL_COLS], on='userId', how='left')
                                  .fillna({c: 0 for c in CONTROL_COLS}))
    print(f"exposed pairs: {len(exposed_pairs):,}; by group: {exposed_pairs.groupby('group').size().to_dict()}")

    def fit_hit(d, label):
        """event-level OLS of hit_1h on treatment, SE clustered by user"""
        d = d.assign(treat=(d['group'] == 'treatment').astype(int))
        m = smf.ols(f'hit_1h ~ treat + {CONTROLS}', data=d).fit(
            cov_type='cluster', cov_kwds={'groups': d['userId']})
        return {**label, 'N': int(m.nobs), 'ctrl_mean': d.loc[d['treat'] == 0, 'hit_1h'].mean(),
                'coef': m.params['treat'], 'se': m.bse['treat'], 'p': m.pvalues['treat']}
    return exposed_pairs, fit_hit


@app.cell
def _(exposed_pairs, fit_hit, pd, rm_base):
    # ------------------------------------------------------------------
    # Stratify by S = list length the LEGACY rule gives on the note.
    # The legacy rule is deterministic per note (same author's recent notes),
    # so control's realised n_rec on a note estimates S, and S is a
    # pre-treatment attribute that applies to treatment events too.
    # Within each stratum the comparison stays an ITT.
    # Counter-example: filtering on realised n_rec == 4 conditions on a
    # post-treatment variable (treatment always shows 4; control only on S=4 notes).
    # ------------------------------------------------------------------
    _c = rm_base[rm_base['group'] == 'control'].copy()
    _c['n_rec'] = _c['recommended_note_list'].apply(len)
    _s = _c.groupby('noteId')['n_rec'].agg(S_mode=lambda x: x.mode().max()).reset_index()
    _t_notes = set(rm_base.loc[rm_base['group'] == 'treatment', 'noteId'])
    _P = exposed_pairs.merge(_s, on='noteId', how='inner')
    _P = _P[_P['noteId'].isin(_t_notes)].copy()       # notes seen by both groups
    _P['substratum'] = _P['S_mode'].apply(lambda s: 'S=4' if s == 4 else ('S=0' if s == 0 else 'S=1-3'))

    # Unit: each user's first exposed view (main) and all exposed views.
    # No click happens before a user's first exposure, so the first-view sample
    # has the same composition in both arms. Later views do not: treatment
    # clicks chain into extra views, so all-views comparisons mix in selection.
    _units = {'first exposed view': lambda d: d.sort_values('anchor').drop_duplicates('userId'),
              'all exposed views': lambda d: d}
    _rows = []
    for _u, _pick in _units.items():
        _d = _pick(_P)
        _rows += [fit_hit(_d, {'unit': _u, 'sample': 'pooled'}),
                  fit_hit(_d[_d['S_mode'] < 4], {'unit': _u, 'sample': 'S<4'})]
        for _st in ['S=0', 'S=1-3', 'S=4']:
            _rows.append(fit_hit(_d[_d['substratum'] == _st], {'unit': _u, 'sample': _st}))
        _w = _pick(exposed_pairs)
        _rows.append(fit_hit(_w[_w['n_rec'] == 4], {'unit': _u, 'sample': 'realised n_rec==4 (wrong)'}))
    strata_table = pd.DataFrame(_rows)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4f}'.format):
        print(strata_table)
    return (strata_table,)


@app.cell
def _(DATA_DIR, FIG_DIR, json, spec_table, strata_table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(exist_ok=True)
    INK, MUTED, BLUE, ORANGE = '#1f2328', '#656d76', '#2f6fdb', '#d9622b'

    def _forest(ax, labels, coef, se, color, truth=None):
        y = range(len(labels))[::-1]
        ax.axvline(0, color=MUTED, lw=1)
        ax.errorbar(coef, list(y), xerr=[1.96 * s for s in se], fmt='o', ms=6,
                    color=color, ecolor=color, elinewidth=2, capsize=0, label='estimate, 95% CI')
        if truth is not None:
            ax.scatter(truth, list(y), marker='|', s=260, color=INK, lw=2.5, zorder=3, label='true effect (DGP)')
        ax.set_yticks(list(y), labels)
        for s in ['top', 'right', 'left']:
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK)

    # figure 1: the hit-rate effect depends on how a "hit" is defined
    _t = spec_table[(spec_table['metric'] == 'hit_rate')]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    _forest(ax, list(_t['spec']), list(_t['coef']), list(_t['se']), BLUE)
    ax.set_xlabel('treatment effect on user-level hit rate', color=INK)
    ax.set_title('Same experiment, five metric definitions', loc='left', color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'hit_rate_by_definition.png', dpi=160)

    # figure 2: decomposition by legacy list length, against the planted truth
    _truth = json.loads((DATA_DIR / 'truth.json').read_text())['first_exposed_view_effect_on_hit_1h']
    _s = strata_table[strata_table['unit'] == 'first exposed view'].set_index('sample').loc[['pooled', 'S=0', 'S=1-3', 'S=4', 'realised n_rec==4 (wrong)']]
    _tv = [_truth['pooled'], _truth['S=0'], _truth['S=1-3'], _truth['S=4'], float('nan')]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    _forest(ax, list(_s.index), list(_s['coef']), list(_s['se']), ORANGE, truth=_tv)
    ax.set_xlabel("effect on P(rec click within 1h), user's first exposed view", color=INK)
    ax.set_title('Where the gain comes from: strata by legacy list length S', loc='left', color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'effect_by_legacy_list_length.png', dpi=160)
    print('figures written to', FIG_DIR)
    return


if __name__ == "__main__":
    app.run()
