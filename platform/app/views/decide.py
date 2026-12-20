"""Decide & Act: the plan, the recommendation for the selection, the discount what-if and the ML score of a promotion."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lib
from lib import ACCENT, NEG, AMBER, INK, GREY, MUTED, NAVY, DEEP, SKY, TEAL, SLATE, BLUE, mad, pct, num

LEVER = {'A': 'Lower the rate', 'B': 'End', 'C': 'End', 'D': 'Target', 'E': 'Extend'}


def seg_name(b, c):
    return f'{lib.BRAND_NAMES.get(b, b)} · {lib.CHANNEL.get(c, c)}'


def plan(D, S):
    P, PM = D['plan'], D['plan_meta']
    if P is None or PM is None:
        return
    T = PM['total']
    lib.tiles([
        ('Plan, next 12 months', mad(T['point'], True), f"90% of draws between {mad(T['p5'], True)} and {mad(T['p95'], True)}", 'pos'),
        ('Promotion money', pct(T['money_given_change_pct'], 0, True), f"{mad(PM['money_given_l12'])} → {mad(PM['money_given_l12'] + T['money_given_change'])}"),
        ('Share of revenue', pct(T['pct_of_revenue'], 1, True), f"of {mad(PM['revenue_l12'])} over the last 12 months"),
    ])
    rows = []
    A = P[P.lever == 'A']
    for r in A.itertuples():
        rows.append(dict(key=(r.brand, r.channel), Action='Lower the rate', Segment=seg_name(r.brand, r.channel),
                         Change=f'{pct(r.rate_now, 1)} → {pct(r.rate_new, 1)}', MAD=r.central, Cautious=r.worst))
    for r in P[P.lever.isin(['B', 'C', 'E'])].itertuples():
        rows.append(dict(key=(r.brand, r.channel), Action=LEVER[r.lever], Segment=r.segment, Change='–', MAD=r.central,
                         Cautious=r.p5))
    T2 = pd.DataFrame(rows)
    hl = None
    if S.segment:
        m = [i for i, kk in enumerate(T2.key) if kk == (S.brand, S.channel)]
        hl = m[0] if m else None
    lib.table(T2.drop(columns='key').rename(columns={'MAD': 'MAD a year', 'Cautious': 'Cautious case'}),
              right=['Change', 'MAD a year', 'Cautious case'],
              fmt={'MAD a year': lambda v: mad(v, True), 'Cautious case': lambda v: mad(v, True)},
              tone={'Cautious case': lambda v: 'neg' if v < 0 else ''}, hl=hl)
    lib.note('Each change touches different customers or brands, so they add up. Cautious case: rate cuts at the top of the measured '
             'response, other changes at the 5th percentile. Revenue only, excluding VAT; assumes next year looks like the last 12 months.')


def plan_lever(D, S):
    """The plan's change for this brand and channel, if there is one."""
    P = D['plan']
    if P is None or not S.segment:
        return None
    r = P[(P.brand == S.brand) & (P.channel == S.channel) & P.lever.isin(['A', 'B', 'C', 'E'])]
    return r.iloc[0] if len(r) else None


def recommendation(D, S):
    lib.section(f'Recommendation · {S.label}')
    r = plan_lever(D, S)
    if r is not None and S.mech is None and S.code is None:
        if r.lever == 'A':
            verb, tone, rg = 'Lower the rate', 'pos', f'a year · cautious case {mad(r.worst, True)}'
            text = f'Keep the offers, lower their rate from {pct(r.rate_now, 1)} to {pct(r.rate_new, 1)}: volume does not follow the deeper rate.'
        elif r.lever == 'B':
            verb, tone, rg = 'End', 'neg', f'a year · 90% of draws {mad(r.p5, True)} to {mad(r.p95, True)}'
            text = 'End these promotions: the same customers buy less of our other brands, so they lose revenue overall.'
        elif r.lever == 'C':
            verb, tone, rg = 'End one offer', 'neg', f'a year · 90% of draws {mad(r.p5, True)} to {mad(r.p95, True)}'
            text = f'End {r.segment.split(",")[0]}; keep the other promotions for this segment.'
        else:
            verb, tone, rg = 'Extend', 'pos', f'a year · 90% of draws {mad(r.p5, True)} to {mad(r.p95, True)}'
            text = f'Extend the offer to {int(r.customers)} more customers who buy the brand without it.'
        st.markdown(f'<div class="card reco"><span class="badge {tone}">{verb}</span><div class="amt">{mad(r.central, True)}</div>'
                    f'<div class="rg">{rg} · part of the plan</div><div class="t">{text}</div></div>', unsafe_allow_html=True)
        return r
    if len(S.episodes) < 15:
        lib.note(f'Only {len(S.episodes)} promotions match. Widen the selection.')
        return None
    rec = lib.recommend(S.episodes, lib.STRICT)
    k = rec['k']
    st.markdown(f'<div class="card reco"><span class="badge {rec["tone"]}">{rec["verb"]}</span>'
                f'<div class="amt {"neg" if k["net"] < 0 else ""}">{mad(k["net"], True)}</div>'
                f'<div class="rg">net extra revenue of these promotions, Y1 to Y4, usual pace (strict) · '
                f'95% range {mad(k["net_ci"][0], True)} to {mad(k["net_ci"][1], True)} · not in the plan</div>'
                f'<div class="t">{rec["act"]}</div></div>', unsafe_allow_html=True)
    return rec


def whatif(D, S):
    lib.section('Discount what-if', 'Same offer, lower rate: how much revenue changes in a year if volume follows the measured response.')
    if not S.segment:
        lib.note('Choose one brand and one channel in the bar above.')
        return
    T, EL, P = D['reco_depth_cuts'], D['elasticity'], D['plan']
    r = T[(T.BRAND == S.brand) & (T.channel == S.channel)]
    if not len(r):
        lib.note('No promotion volume for this segment in the last 12 months.')
        return
    r = r.iloc[0]
    srcs = {'brand x channel': ('A_main_bc', f'{r.BRAND}_{r.channel}'), 'brand': ('A_main_BRAND', r.BRAND), 'channel': ('A_main_channel', r.channel)}
    labels = {'brand x channel': 'This brand in this channel', 'brand': 'This brand, all channels', 'channel': 'All brands in this channel'}
    plan_src = None
    if P is not None:
        pr = P[(P.lever == 'A') & (P.brand == r.BRAND) & (P.channel == r.channel)]
        if len(pr):
            plan_src = 'brand' if 'brand level' in str(pr.response_source.iloc[0]) else str(pr.response_source.iloc[0])
    dflt = plan_src if plan_src in srcs else (r.b_source if r.b_source in srcs else 'brand x channel')
    nm = seg_name(r.BRAND, r.channel)
    c1, c2 = st.columns([1, 2])
    with c1:
        src = st.radio('Volume response measured on', list(srcs), index=list(srcs).index(dflt), key=f'wi_src_{nm}',
                       format_func=lambda x: labels[x] + ('  · used' if x == dflt else ''))
        now = float(r.depth_now)
        top = float(max(0.30, round(2 * now + 0.05, 2)))
        new = st.slider('New discount rate', 0.0, round(top * 100, 2), float(round(r.depth_new * 100, 2)), 0.01, format='%.1f%%',
                        key=f'wi_rate_{nm}') / 100
    e = EL[(EL.spec == srcs[src][0]) & (EL.group == srcs[src][1])].iloc[0]
    dE = EL[(EL.spec == srcs[dflt][0]) & (EL.group == srcs[dflt][1])].iloc[0]
    V = r.promo_volume_l12
    g_c, g_w = lib.gain(V, now, new, max(e.b, 0)), lib.gain(V, now, new, max(e.hi, 0))
    if src == r.b_source:   # same inputs as the pipeline's what-if: both must agree
        ref = lib.depth_whatif(r.BRAND, r.channel, new)
        assert abs(ref['gain_central'] - g_c) < 1e-6 and abs(ref['gain_worst'] - g_w) < 1e-6
    with c2:
        lib.tiles([
            ('Rate', f'{pct(now, 1)} → {pct(new, 1)}', f'on {mad(r.promo_revenue_l12)} sold on promotion a year'),
            ('Revenue change', mad(g_c, True), 'a year, expected', 'pos' if g_c >= 0 else 'neg'),
            ('Cautious case', mad(g_w, True), 'volume at the top of its range', 'pos' if g_w >= 0 else 'neg'),
        ])
        d = np.linspace(0, top, 121)
        f = go.Figure()
        f.add_trace(go.Scatter(x=d, y=lib.gain(V, now, d, max(e.hi, 0)), name='Cautious', line=dict(color=SKY, width=2.5, dash='dot'),
                               hovertemplate='%{x:.1%}: %{y:+,.0f} MAD<extra>cautious</extra>'))
        f.add_trace(go.Scatter(x=d, y=lib.gain(V, now, d, max(e.b, 0)), name='Expected', line=dict(color=DEEP, width=2.5),
                               hovertemplate='%{x:.1%}: %{y:+,.0f} MAD<extra>expected</extra>'))
        f.add_trace(go.Scatter(x=[now, new], y=[0, g_c], mode='markers+text', text=['today', 'new'], textposition='top center',
                               marker=dict(size=[8, 11], color=[NAVY, DEEP], line=dict(color='#FFFFFF', width=2)), textfont=dict(color=NAVY, size=12), showlegend=False, hoverinfo='skip'))
        f.add_hline(y=0, line_color='#E5E7EB')
        f.update_xaxes(title='Discount rate', tickformat='.0%')
        f.update_yaxes(title='MAD a year')
        lib.chart(f, 260)
    cannot = str(e.verdict).startswith('offer barely')
    if cannot and src != dflt:
        lib.action(f'Why the cautious case collapses: on {labels[src].lower()} the rate barely moved in three years (about '
                   f'±{100 * e.offer_within_sd:.1f} point), so the response cannot be measured and its range is huge. This is Test 1: one '
                   f'assumption changed. The decision uses {labels[dflt].lower()}, where the rate really varied: '
                   f'{mad(lib.gain(V, now, new, max(dE.b, 0)), True)} expected, {mad(lib.gain(V, now, new, max(dE.hi, 0)), True)} cautious. '
                   'That is why we test it on half the wholesalers first.', 'warn', 'Test 1')
    elif new < now and g_w >= 0:
        lib.action(f'Move {nm} from {pct(now, 1)} to {pct(new, 1)}: {mad(g_c, True)} a year, still {mad(g_w, True)} in the cautious case.', 'do')
    elif new < now and g_c >= 0:
        lib.action(f'{mad(g_c, True)} expected, but the cautious case loses {mad(-g_w)}: test the lower rate on a few customers first.',
                   'warn', 'Test first')
    elif new > now:
        lib.action(f'A deeper rate changes revenue by {mad(g_c, True)} (cautious {mad(g_w, True)}).', 'do' if g_w > 0 else 'stop',
                   'Action' if g_w > 0 else 'Avoid')
    else:
        lib.action(f'At {pct(new, 1)} revenue changes by {mad(g_c, True)}: keep today\'s rate.', 'warn', 'Keep')


def scorer(D, S):
    lib.section('Score a promotion before launch (ML)', 'LightGBM trained on past promotions: chance that own-brand revenue added '
                'beats the money given. Same model as Test 2.')
    if not S.segment:
        lib.note('Choose one brand and one channel in the bar above.')
        return
    PS, TP, CU = D['pair_state'], D['promo_templates'], D['customers']
    ps = PS[(PS.BRAND == S.brand) & (PS.channel == S.channel)].merge(CU[['CodeClient', 'rev', 'big_cust']], on='CodeClient')
    ps = ps.sort_values(['big_cust', 'rev'], ascending=[True, False])
    tp = TP[(TP.BRAND == S.brand) & (TP.channel == S.channel)].sort_values(['last_used', 'uses'], ascending=False)
    if S.code is not None and S.code in set(tp.code):
        tp = pd.concat([tp[tp.code == S.code], tp[tp.code != S.code]])
    if not len(ps) or not len(tp):
        lib.note('No customer or past promotion for this segment.')
        return
    c1, c2, c3, c4 = st.columns([1.2, 1.6, 1, 0.9])
    cid = c1.selectbox('Customer', ps.CodeClient.tolist(), key=f'sc_cust_{S.brand}_{S.channel}', help='Largest accounts first.')
    code = c2.selectbox('Promotion', tp.code.tolist(), key=f'sc_code_{S.brand}_{S.channel}', help='Promotions used on this segment, latest first.')
    t = tp[tp.code == code].iloc[0]
    depth = c3.slider('Depth', 0.0, 40.0, float(round(100 * (t.depth if pd.notna(t.depth) else 0.09), 1)), 0.5, format='%.1f%%',
                      key=f'sc_depth_{code}') / 100
    month = c4.selectbox('Start month', list(range(1, 13)), index=3, key='sc_month', format_func=lambda m_: pd.Timestamp(2018, m_, 1).strftime('%B'))
    s_ = ps[ps.CodeClient == cid].iloc[0]
    feats = dict(BRAND=S.brand, ACTIVITE='SOD' if S.brand in ('FZO', 'ZST') else 'EAU', channel=S.channel, mechanic=t.mechanic, scope=t.scope,
                 zone=s_.zone, branch=str(s_.branch), depth=depth, threshold=t.threshold, value_threshold=t.value_threshold,
                 pace26=s_.pace26, lvl26=s_.lvl26, buy_freq26=s_.buy_freq26, cust_pace26=s_.cust_pace26, n_brands=s_.n_brands,
                 wk_since_order=s_.wk_since_order, wk_since_promo=s_.wk_since_promo, promos_52w=s_.promos_52w, past_roi_own=s_.past_roi_own,
                 past_n=s_.past_n, promo_share26=s_.promo_share26, month=month, ramadan=0.0, pre_ramadan=0.0, pre_adha=0.0,
                 summer=float(month in (6, 7, 8)))
    p, contrib = lib.score(feats)
    color = TEAL if p >= 0.6 else (BLUE if p >= 0.4 else SLATE)
    a, b = st.columns([1, 2])
    with a:
        st.markdown(f'<div class="tile"><div class="lab">Chance it pays back</div><div class="val" style="color:{color};font-size:32px;line-height:40px">'
                    f'{p:.0%}</div><div class="meter"><div style="width:{p * 100:.0f}%;background:{color}"></div></div>'
                    f'<div class="sub">{cid} · {code} at {pct(depth, 1)}</div></div>', unsafe_allow_html=True)
    with b:
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(4)
        rows = pd.DataFrame({'Top reasons': [lib.FEATURE_WORDS.get(i, i).capitalize() for i in top.index],
                             'Effect': ['raises the chance' if v > 0 else 'lowers the chance' for v in top.values]})
        lib.table(rows, tone={'Effect': lambda v: 'pos' if v.startswith('raises') else 'neg'})
    if p >= 0.6:
        lib.action(f'Run it: {p:.0%} chance it brings back more than it gives.', 'do', 'Run')
    elif p >= 0.4:
        lib.action(f'Borderline ({p:.0%}): run it only as a test, or try another depth.', 'warn', 'Test')
    else:
        lib.action(f'Skip it ({p:.0%}): promotions scored below 40% gave back less than they cost in the test year.', 'stop', 'Skip')


def render(D, S):
    P, PM = D['plan'], D['plan_meta']
    if PM is not None:
        n = P[P.lever.isin(['A', 'B', 'C', 'E'])].lever.nunique()
        words = {3: 'Three', 4: 'Four', 5: 'Five'}.get(n, str(n))
        lib.head('Decide & Act', f'{words} changes: about {mad(PM["total"]["point"], True)} more revenue a year',
                 'Lower the rate where volume does not follow it, end the promotions that take sales from our other brands, extend where '
                 'promotions pay back.')
    else:
        lib.head('Decide & Act', 'What to change')
    plan(D, S)
    recommendation(D, S)
    whatif(D, S)
    scorer(D, S)
