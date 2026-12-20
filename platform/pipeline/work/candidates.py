"""Decision candidates + Test 1 (same KPI under several references).

Usage: python3 src/candidates.py [OUT_DIR]
Reads out/episodes.parquet (from impact.py). For each candidate promo code (or segment) reports the
net incremental revenue (MAD excl. VAT) and its parts under every reference, with bootstrap 95% ranges
over episodes, plus the figure for the last 12 months of data (Mar Y3 - Feb Y4).
"""
import sys, os, json
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'out')
RNG = np.random.default_rng(11)
REFS = {'ML hybrid (promo-free weeks, seasonal ML)': 'main', 'LightGBM only': 'lgb_only',
        'Mean of last 8 promo-free weeks (rule)': 'mean8', 'Typical week (pair average, no season)': 'typical_week',
        'Same month, promo-free weeks': 'same_month', 'Usual pace, last 26 weeks (all weeks)': 'runrate26',
        'Usual pace, same weeks last year (all weeks)': 'runrate_ly'}
CANDIDATES = {'2016_VVR33_24%': ('code', '2016_VVR33_24%'), 'PP_VIVA33_24.12%': ('code', 'PP_VIVA33_24.12%'),
              'PP_SLV200 (10+1)': ('code', 'PP_SLV200 (10+1)'), 'PP_BRYZA5L_11P_9.09%': ('code', 'PP_BRYZA5L_11P_9.09%'),
              'PP_PRL1L>5P_9%': ('code', 'PP_PRL1L>5P_9%')}


def boot(v, n=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if not len(v):
        return [np.nan, np.nan]
    s = [v[RNG.integers(0, len(v), len(v))].sum() for _ in range(n)]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def describe(g):
    yrs = (g.start.max() - g.start.min()).days / 365.25
    r = {'episodes': len(g), 'customers': int(g.CodeClient.nunique()), 'channel': sorted(g.channel.unique()),
         'first': str(g.start.min().date()), 'last': str(g.start.max().date()),
         'promo_revenue': float(g.rev_during.sum()), 'discount_given': float(g.discount.sum()),
         'free_goods_given': float(g.freegoods.sum()), 'years_active': round(yrs, 2), 'refs': {}}
    for lab, k in REFS.items():
        h = g.dropna(subset=[f'net_{k}'])
        r['refs'][lab] = {'n': len(h), 'during': float(h[f'during_{k}'].sum()), 'after': float(h[f'after_{k}'].sum()),
                          'other_brands': float(h[f'other_{k}'].sum()), 'free_goods': float(h.freegoods.sum()),
                          'net': float(h[f'net_{k}'].sum()), 'net_95CI': boot(h[f'net_{k}']),
                          'net_last12m': float(h[h.last12][f'net_{k}'].sum()),
                          'subsidy_share': float(min(1, h[f'base_during_{k}'].sum() / max(h.rev_during.sum(), 1e-9)))}
    return r


def main():
    E = pd.read_parquet(f'{OUT}/episodes.parquet')
    E = E[~E.always_on]
    res = {}
    for name, (col, val) in CANDIDATES.items():
        g = E[E[col] == val]
        if len(g):
            res[name] = describe(g)
    with open(f'{OUT}/candidates_test1.json', 'w') as f:
        json.dump(res, f, indent=1)
    rows = []
    for name, r in res.items():
        for lab, v in r['refs'].items():
            rows.append(dict(candidate=name, reference=lab, episodes=v['n'], during=round(v['during']),
                             after=round(v['after']), other_brands=round(v['other_brands']),
                             free_goods=round(v['free_goods']), net=round(v['net']),
                             net_lo=round(v['net_95CI'][0]), net_hi=round(v['net_95CI'][1]),
                             net_last12m=round(v['net_last12m']), subsidy_share=round(v['subsidy_share'], 2)))
    T = pd.DataFrame(rows)
    T.to_csv(f'{OUT}/candidates_test1.csv', index=False)
    pd.set_option('display.width', 250)
    print(T.to_string(index=False))


if __name__ == '__main__':
    main()
