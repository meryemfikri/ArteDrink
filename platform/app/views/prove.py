"""Prove: actual vs baseline during and after the promotion, Test 1 (two comparisons), return per dirham given, Test 2."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lib
from lib import ACCENT, NEG, INK, GREY, LIGHT, MUTED, NAVY, DEEP, SKY, MIST, REFERENCES, mad, pct, num

TWO = {lib.STRICT: 'Usual pace (strict)', 'main': 'ML baseline (promo-free weeks)'}


def verdict(R):
    a, b = R.loc[lib.STRICT], R.loc['main']
    if np.sign(a.net) != np.sign(b.net):
        return 'Reverses', 'neg', 'the sign flips with the comparison: the promotion mostly buys orders that would have come anyway'
    if (a.lo > 0 and b.lo > 0) or (a.hi < 0 and b.hi < 0):
        return 'Holds', 'pos', f'{"positive" if a.net > 0 else "negative"} under both, with both ranges on the same side of zero'
    return 'Uncertain', 'neutral', 'same sign under both, but a range crosses zero'


def lift(D, S):
    E, W = S.episodes, D['episode_weeks']
    ref = st.segmented_control('Compare with', list(TWO), default=lib.STRICT, key='pv_ref', format_func=lambda k: TWO[k]) or lib.STRICT
    k = lib.kpis(E, ref)
    lib.tiles([
        ('Net extra revenue', mad(k['net'], True), f"95% range {mad(k['net_ci'][0], True)} to {mad(k['net_ci'][1], True)}",
         'neg' if k['net'] < 0 else 'pos'),
        ('Sold during promotions', mad(k['promo_rev']), f"{pct(k['subsidy'])} would have come anyway"),
        ('After the promotion', mad(k['after'], True), 'next 4 weeks vs the comparison', 'neg' if k['after'] < 0 else ''),
        ('Other brands, same customers', mad(k['other'], True), 'negative = taken from our own brands', 'neg' if k['other'] < 0 else ''),
    ])
    w = W[W.episode_id.isin(E.episode_id.values)]
    col = REFERENCES[ref][2]
    prof = (w.groupby(['x_order', 'x_label']).agg(actual=('actual', 'mean'), base=(col, 'mean'), n=('actual', 'size'))
            .reset_index().sort_values('x_order'))
    prof = prof[prof.n >= max(5, 0.05 * len(E))]
    f = go.Figure()
    dur = prof[prof.x_label.str.startswith('D')]
    if len(dur):
        f.add_vrect(x0=dur.x_label.iloc[0], x1=dur.x_label.iloc[-1], fillcolor=SKY, opacity=.18, line_width=0,
                    annotation_text='promotion', annotation_position='top left', annotation_font=dict(color=DEEP, size=12))
    f.add_trace(go.Scatter(x=prof.x_label, y=prof.base, name=f'Without promotion ({TWO[ref]})', mode='lines',
                           line=dict(color=MUTED, width=2, dash='dot'), hovertemplate='%{x}: %{y:.0f} MAD<extra></extra>'))
    f.add_trace(go.Scatter(x=prof.x_label, y=prof.actual, name='Actual', mode='lines+markers', line=dict(color=DEEP, width=2.5),
                           marker=dict(size=6, color=DEEP, line=dict(color='#FFFFFF', width=1.5)), hovertemplate='%{x}: %{y:.0f} MAD<extra></extra>'))
    f.update_yaxes(title='MAD per customer and brand, per week')
    f.update_xaxes(title='B = weeks before · D = promotion weeks · A = weeks after')
    lib.chart(f, 320)


def test1(D, S):
    lib.section('Test 1 · does the comparison change the answer?')
    R = lib.all_refs(S.episodes).set_index('key')
    v, tone, why = verdict(R)
    rows = pd.DataFrame({'Comparison': [TWO[lib.STRICT], TWO['main']],
                         'What it asks': ['Did the promotion beat this customer\'s normal buying?', 'What if there had been no offer at all?'],
                         'Net extra revenue': [R.loc[lib.STRICT].net, R.loc['main'].net],
                         '95% range': [f'{mad(R.loc[lib.STRICT].lo, True)} to {mad(R.loc[lib.STRICT].hi, True)}',
                                       f'{mad(R.loc["main"].lo, True)} to {mad(R.loc["main"].hi, True)}']})
    lib.table(rows, right=['Net extra revenue', '95% range'], fmt={'Net extra revenue': lambda x: mad(x, True)},
              tone={'Net extra revenue': lambda x: 'pos' if x > 0 else 'neg'})
    st.markdown(f'<p class="note"><span class="badge {tone}">{v}</span>&nbsp; {why.capitalize()}.</p>', unsafe_allow_html=True)
    return v


def value(D, S):
    lib.section('Return per dirham given', 'Plan method: pace before and after the promotion, adjusted for season, minus same-type brands lost, '
                'minus free units, divided by the money given.')
    if S.brand is None:
        lib.note('Choose a brand to see its return.')
        return None
    if S.channel:
        t = D['score_brand_channel']
        r = t[(t.BRAND == S.brand) & (t.channel == S.channel)]
    else:
        t = D['score_brand']
        r = t[t.BRAND == S.brand]
    if not len(r):
        lib.note('No scored promotion for this selection.')
        return None
    r = r.iloc[0]
    lo, hi = lib.rng(r.roi_95)
    tone = 'pos' if lo >= 1 else ('neg' if hi <= 0 else '')
    word = 'pays back for certain' if tone == 'pos' else 'loses money for certain' if tone == 'neg' else 'range crosses zero: no certain call'
    lib.tiles([
        (lib.BRAND_NAMES[S.brand] + (f' · {lib.CHANNEL[S.channel]}' if S.channel else ''), f'{num(r.roi)} MAD per MAD',
         f'95% range {num(lo)} to {num(hi)} · {word}', tone),
        ('Net extra revenue, Y1 to Y4', mad(r.net, True), f'on {mad(r.money_given)} given · {int(r.n_customers)} customers', 'neg' if r.net < 0 else ''),
        ('Same-type brands, same customers', mad(r.other_same, True), 'other waters (or sodas) bought less', 'neg' if r.other_same < 0 else ''),
    ])
    return tone


def test2(D):
    lib.section('Test 2 · do the models beat a simple rule?', 'Trained before March Y3, tested on the 12 months after, same cases, 95% ranges.')
    T2, MR = D['test2_model_vs_rules'], D['model_results']
    m = T2['models']
    ml, rule = m['Hybrid_50pct_LGB_50pct_mean8'], m['Rule_mean_last8_clean']
    d = T2['diff_Hybrid_50pct_LGB_50pct_mean8_minus_Rule_mean_last8_clean_95CI']
    a, p = MR['p_model'], MR[MR['auc_gain_vs_best_rule']['rule']]
    g = MR['auc_gain_vs_best_rule']['gain_95']
    rows = pd.DataFrame({
        'Question': ['Sales without promotion (8 weeks, MAD error, lower is better)', 'Will a promotion pay back? (AUC, higher is better)'],
        'ML model': [f"{ml['MAE_8week_sum']:.1f} ({ml['MAE_8week_sum_95CI'][0]:.1f} to {ml['MAE_8week_sum_95CI'][1]:.1f})",
                     f"{a['auc']:.2f} ({a['auc_95'][0]:.2f} to {a['auc_95'][1]:.2f})"],
        'Best simple rule': [f"{rule['MAE_8week_sum']:.1f} ({rule['MAE_8week_sum_95CI'][0]:.1f} to {rule['MAE_8week_sum_95CI'][1]:.1f})",
                             f"{p['auc']:.2f} ({p['auc_95'][0]:.2f} to {p['auc_95'][1]:.2f})"],
        'Difference (95%)': [f'{num(d[0])} to {num(d[1])} MAD', f'{num(g[0], 2, True)} to {num(g[1], 2, True)}'],
        'Winner': ['ML' if d[1] < 0 else 'Tie', 'ML' if g[0] > 0 else 'Tie']})
    lib.table(rows, right=['ML model', 'Best simple rule', 'Difference (95%)', 'Winner'],
              tone={'Winner': lambda x: 'pos' if x == 'ML' else ''})
    lib.note(f'Baseline: LightGBM (Poisson) blended 50/50 with the last-8-weeks rule, {T2["test_windows"]:,} test windows. '
             f'Rule: last 8 promo-free weeks. Score: LightGBM on what is known before a promotion starts, {MR["n_test"]} test promotions; '
             f'rule: this customer-brand\'s past hit rate.')


def render(D, S):
    lib.head('Prove', 'Did the promotion create revenue?', f'{S.label} · {len(S.episodes):,} promotions on '
             f'{S.episodes.CodeClient.nunique()} customers. Actual sales against what this customer would have bought anyway, during the '
             f'promotion and in the 4 weeks after.')
    if len(S.episodes) < 15:
        lib.action(f'Only {len(S.episodes)} promotions match this selection. Widen it (fewer filters) to judge them.', 'warn', 'Too few')
        return
    lift(D, S)
    v = test1(D, S)
    tone = value(D, S)
    test2(D)
    rec = lib.recommend(S.episodes, lib.STRICT)
    kind = {'pos': 'do', 'neg': 'stop', 'neutral': 'warn'}[rec['tone']]
    lib.action(f'<b>{rec["verb"]}.</b> {rec["act"]} Test 1: {v.lower()}.', kind, 'Evidence')
