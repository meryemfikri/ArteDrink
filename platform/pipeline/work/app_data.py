"""Precompute the small tables the Streamlit app reads (no raw data in the app).

Usage: python3 src/app_data.py [OUT_DIR]
Needs: out/panel_with_baseline.parquet, out/episodes.parquet (prep.py -> baseline.py -> impact.py).
Writes into out/app/:
  episodes_app.parquet  one row per promo episode + customer segment columns
  episode_weeks.parquet  weekly actual vs every reference, 8 weeks before -> during -> 4 weeks after
  pair_year.parquet      revenue and promo revenue per customer x brand x year (dependency, overview)
  overview.json          headline figures for the overview page
"""
import sys, os, json
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'out')
APP = os.path.join(OUT, 'app')
os.makedirs(APP, exist_ok=True)
BEFORE, MAXDUR, AFTER = 8, 8, 4
WEEKLY_REFS = {'main': 'base_main', 'lgb_only': 'base_lgb', 'mean8': 'base_mean8',
               'typical_week': 'base_typical', 'same_month': 'base_season'}


def main():
    p = pd.read_parquet(f'{OUT}/panel_with_baseline.parquet')
    p['base_main'] = np.where(p.lvl8.notna(), p.base_ml, p.base_lgb)
    E = pd.read_parquet(f'{OUT}/episodes.parquet').reset_index(drop=True)
    E['episode_id'] = np.arange(len(E))

    # customer segments: size tier by total revenue, promo dependency tier by share of revenue under promo
    cust = p.groupby('CodeClient').agg(rev=('rev', 'sum'), prev=('promo_rev', 'sum'))
    cust['dep'] = cust.prev / cust.rev
    q = cust.rev.rank(pct=True)
    cust['size_tier'] = np.where(q > 2 / 3, 'Large accounts', np.where(q > 1 / 3, 'Mid accounts', 'Small accounts'))
    cust['dependency_tier'] = np.where(cust.dep >= 0.8, 'Promo-dependent (80%+)',
                                       np.where(cust.dep >= 0.5, 'Mixed (50-80%)', 'Mostly promo-free (<50%)'))
    E = E.merge(cust[['size_tier', 'dependency_tier']], left_on='CodeClient', right_index=True, how='left')
    E['brand'] = E.BRAND
    E.to_parquet(f'{APP}/episodes_app.parquet', index=False)

    # weekly profile around each short episode
    by = {k: g.set_index('t') for k, g in p.groupby(['CodeClient', 'BRAND'])}
    rows = []
    for e in E[~E.always_on].itertuples():
        own = by[(e.CodeClient, e.BRAND)]
        t0 = int(own.index[own.week == e.start][0])
        t1 = t0 + int(e.n_weeks) - 1
        a1 = t1 + int(e.after_weeks)
        pre26 = own.loc[t0 - 26:t0 - 1].rev
        rr26 = pre26.mean() if len(pre26) >= 8 else np.nan
        ly = own.loc[t0 - 52:a1 - 52].rev
        rrly = ly.mean() if len(ly) >= 3 else np.nan
        for t in range(t0 - BEFORE, a1 + 1):
            if t not in own.index:
                continue
            if t < t0:
                phase, k = 'before', t - t0
            elif t <= t1:
                phase, k = 'during', min(t - t0 + 1, MAXDUR)
            else:
                phase, k = 'after', t - t1
            w = own.loc[t]
            r = dict(episode_id=e.episode_id, phase=phase, k=k, actual=w.rev,
                     runrate26=rr26, runrate_ly=rrly)
            for nm, col in WEEKLY_REFS.items():
                r[nm] = w[col]
            rows.append(r)
    W = pd.DataFrame(rows)
    order = {'before': 0, 'during': 1, 'after': 2}
    W['x_order'] = W.phase.map(order) * 100 + W.k
    W['x_label'] = np.where(W.phase == 'before', 'B' + W.k.astype(str),
                            np.where(W.phase == 'during', 'D' + W.k.astype(str), 'A+' + W.k.astype(str)))
    W.loc[(W.phase == 'during') & (W.k == MAXDUR), 'x_label'] = f'D{MAXDUR}+'
    W.to_parquet(f'{APP}/episode_weeks.parquet', index=False)

    # pair x year
    p['year'] = p.week.dt.year
    py = p.groupby(['CodeClient', 'BRAND', 'year', 'TYPE_CANAL']).agg(
        rev=('rev', 'sum'), promo_rev=('promo_rev', 'sum'), discount=('disc_value', 'sum'),
        free_goods=('fg_value', 'sum')).reset_index()
    py = py.merge(cust[['size_tier', 'dependency_tier']], left_on='CodeClient', right_index=True, how='left')
    py.to_parquet(f'{APP}/pair_year.parquet', index=False)

    # overview figures (full years only; Y4 has Jan-Feb only)
    yrs = [2015, 2016, 2017]
    pp = p[p.year.isin(yrs)]
    clean = pp[pp.clean]
    ov = {
        'years': yrs,
        'revenue': pp.groupby('year').rev.sum().round(0).tolist(),
        'promo_share': (pp.groupby('year').promo_rev.sum() / pp.groupby('year').rev.sum()).round(3).tolist(),
        'promo_cost': (pp.groupby('year').disc_value.sum() + pp.groupby('year').fg_value.sum()).round(0).tolist(),
        'promo_free_week_avg': clean.groupby('year').rev.mean().round(1).tolist(),
        'promo_free_buy_prob': clean.groupby('year').rev.apply(lambda x: (x > 0).mean()).round(3).tolist(),
        'always_on_share': float(E[E.always_on].rev_during.sum() / p.rev.sum()),
        'n_episodes': int(len(E)), 'n_short': int((~E.always_on).sum()),
        'total_revenue': float(p.rev.sum()),
    }
    S = json.load(open(f'{OUT}/impact_summary.json'))
    ov['short_totals'] = {k: S['totals']['short_episodes'][k] for k in
                          ('promo_rev', 'net', 'net_runrate26', 'net_runrate_ly', 'net_placebo_adj',
                           'subsidy_share', 'subsidy_runrate26', 'subsidy_runrate_ly')}
    with open(f'{APP}/overview.json', 'w') as f:
        json.dump(ov, f, indent=1)
    print('episodes', len(E), 'episode weeks', len(W), 'pair-years', len(py))
    print(json.dumps({k: v for k, v in ov.items() if k != 'short_totals'}))


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    main()
