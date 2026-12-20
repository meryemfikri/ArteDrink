"""Explore: the 74% vs 21% fact and where promotion money goes, by brand, channel and promotion type."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lib
from lib import ACCENT, NEG, INK, GREY, LIGHT, NAVY, DEEP, BLUE, TEAL, SKY, mad, pct, yl

YEARS = [2015, 2016, 2017]


def agg(C, key=None):
    g = C[C.year.isin(YEARS)].groupby(([key] if key else []) + ['year'])[['rev', 'promo_rev', 'discount', 'free_goods', 'V']].sum()
    g['given'] = g.discount + g.free_goods
    return g


def render(D, S):
    C, X = D['cube'], D['explore']
    y = agg(C)
    y['share'] = y.promo_rev / y.rev
    gr, gg = y.rev[2017] / y.rev[2015] - 1, y.given[2017] / y.given[2015] - 1
    lib.head('Explore', 'ArteDrink pays more every year to sell roughly the same base',
             f'From Y1 to Y3, promotion money (discounts and free units) grew {pct(gg)}. Revenue grew {pct(gr)}.')
    lib.tiles([
        ('Promotion money, Y1 → Y3', pct(gg, signed=True), f'{mad(y.given[2015])} → {mad(y.given[2017])}', '', lib.spark(y.given, DEEP)),
        ('Revenue, Y1 → Y3', pct(gr, signed=True), f'{mad(y.rev[2015])} → {mad(y.rev[2017])}', '', lib.spark(y.rev, NAVY)),
        ('Revenue sold on promotion, Y3', pct(y.share[2017]), f'Y1: {pct(y.share[2015])} · Y2: {pct(y.share[2016])}', '', lib.spark(y.share, BLUE)),
        ('A week without promotion', f"{X['promofree_week']['2017']:.0f} MAD", f"per customer and brand in Y3 · Y1: {X['promofree_week']['2015']:.0f} MAD",
         '', lib.spark([X['promofree_week'][k] for k in ('2015', '2016', '2017')], TEAL)),
    ])

    sub = C
    if S.brand:
        sub = sub[sub.BRAND == S.brand]
    if S.channel:
        sub = sub[sub.TYPE_CANAL == S.channel]
    s = agg(sub)
    seg = ' · '.join(x for x in [lib.BRAND_NAMES.get(S.brand, 'All brands'), lib.CHANNEL.get(S.channel, 'all channels')])
    f = go.Figure()
    xs = [yl(v) for v in s.index]
    for name, col, color in (('Promotion money', 'given', DEEP), ('Revenue', 'rev', NAVY)):
        v = 100 * s[col] / s[col].iloc[0]
        f.add_trace(go.Scatter(x=xs, y=v, name=name, mode='lines+markers+text', line=dict(color=color, width=2), marker=dict(size=7),
                               text=[f'{t:.0f}' for t in v], textposition='top center', textfont=dict(color=color, size=12),
                               fill='tozeroy' if col == 'given' else None, fillcolor='rgba(125,211,252,.12)',
                               hovertemplate='%{x}: %{y:.0f}<extra>' + name + '</extra>'))
    f.update_yaxes(title='Index, Y1 = 100')
    lib.section(f'Revenue vs promotion money · {seg}')
    lib.chart(f, 300)

    lib.section('Where the money goes, Y3')
    by = st.segmented_control('Break down by', ['Brand', 'Channel', 'Promotion type'], default='Brand', key='ex_by') or 'Brand'
    key, name, sel = {'Brand': ('BRAND', lib.BRAND_NAMES, S.brand), 'Channel': ('TYPE_CANAL', lib.CHANNEL, S.channel),
                      'Promotion type': ('mechanic', lib.MECH, S.mech)}[by]
    g = agg(C, key)
    t3 = g.xs(2017, level='year')
    t1 = g.xs(2015, level='year')
    T = pd.DataFrame({by: [name.get(i, i) for i in t3.index], 'Revenue': t3.rev.values, 'On promotion': (t3.promo_rev / t3.rev).values,
                      'Promotion money': t3.given.values, 'Discount rate': (t3.given / t3.V).values,
                      'Money, Y1 → Y3': (t3.given / t1.given.reindex(t3.index).where(lambda v: v > 0) - 1).values,
                      'Revenue, Y1 → Y3': (t3.rev / t1.rev.reindex(t3.index).where(lambda v: v > 0) - 1).values}, index=t3.index)
    if key == 'mechanic':
        T.loc['NONE', ['On promotion', 'Discount rate', 'Money, Y1 → Y3']] = float('nan')
    T = T.sort_values('Revenue', ascending=False)
    hl = sel if sel in T.index else None
    T = T.reset_index(drop=True) if hl is None else T
    lib.table(T if hl is None else T, right=list(T.columns[1:]),
              fmt={'Revenue': lambda v: mad(v), 'On promotion': lambda v: '–' if pd.isna(v) else pct(v), 'Promotion money': lambda v: mad(v),
                   'Discount rate': lambda v: '–' if pd.isna(v) else pct(v, 1),
                   'Money, Y1 → Y3': lambda v: '–' if pd.isna(v) else pct(v, signed=True),
                   'Revenue, Y1 → Y3': lambda v: '–' if pd.isna(v) else pct(v, signed=True)},
              hl=hl, tone={})
    lib.note('Discount rate = promotion money / value of everything shipped at list price. List prices never changed, so the discount is '
             'the only price that moved. Highlighted: your selection.')
    lib.action(f'{pct(y.share[2017])} of revenue is now sold on promotion and the money grows {gg / gr:.1f} times faster than revenue. '
               'Next: check which promotions really create revenue (Prove).', 'warn', 'So what')
