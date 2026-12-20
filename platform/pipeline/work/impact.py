"""Impact: net incremental revenue of every promo episode, segment ranking, Test 1.

Usage: python3 src/impact.py [OUT_DIR]
Episode = run of promo weeks for one customer x brand (gaps of up to 2 weeks without a promo line merged).
For each episode (all MAD excl. VAT, revenue only, never profit):
  during   = sum(actual - baseline) over the episode weeks
  after    = sum(actual - baseline) over the 4 weeks after (cut at the pair's next promo week)
  other    = sum(actual - baseline) of the same customer's OTHER brands in non-promo weeks
             from episode start to end of the after window (negative = cannibalisation)
  freegoods= value of free units given (free units x normal unit price)
  net incremental revenue = during + after + other - freegoods   (%-discounts are already netted in revenue)
  subsidy share = baseline during / actual during (share of promo revenue that would have come anyway)
Main baseline: hybrid 50% LightGBM + 50% mean of last 8 clean weeks (LightGBM alone where no clean history).
Uncertainty: bootstrap over episodes (95% range) and spread across baseline variants.
"""
import sys, os, json
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'out')
GAP, AFTER, LONG = 2, 4, 12
BASES = {'main': 'base_main', 'lgb_only': 'base_lgb', 'mean8': 'base_mean8', 'last_year': 'base_ly',
         'typical_week': 'base_typical', 'same_month': 'base_season'}
RUNRATE = ['runrate26', 'runrate_ly', 'placebo_adj']  # conservative references: all weeks, promo included
RNG = np.random.default_rng(7)
LAST12 = pd.Timestamp('2017-03-01')


def episodes(p):
    p = p.sort_values(['CodeClient', 'BRAND', 't'])
    pr = p[p.promo]
    gap = pr.groupby(['CodeClient', 'BRAND']).t.diff()
    eid = (gap.isna() | (gap > GAP + 1)).cumsum()
    ep = pr.groupby(eid).agg(CodeClient=('CodeClient', 'first'), BRAND=('BRAND', 'first'),
                             t0=('t', 'min'), t1=('t', 'max'), start=('week', 'min'))
    ep['n_weeks'] = ep.t1 - ep.t0 + 1
    nxt = ep.groupby(['CodeClient', 'BRAND']).t0.shift(-1)
    ep['a1'] = np.minimum(ep.t1 + AFTER, nxt.fillna(10 ** 6) - 1)
    return ep.reset_index(drop=True)


def placebo(p, bycust):
    """Placebo episodes: ordinary (non-promo) order weeks, same window and same run-rate reference.
    Their 'excess' measures how much any window that starts with an order beats the usual pace,
    promo or not (the order would have come anyway). Returned per customer x brand."""
    rows = []
    pp = p.sort_values(['CodeClient', 'BRAND', 't'])
    promo_t = pp[pp.promo].groupby(['CodeClient', 'BRAND']).t.apply(np.array).to_dict()
    for r in pp[(~pp.promo) & (pp.rev > 0)].itertuples():
        g = bycust[r.CodeClient]; own = g.loc[r.BRAND]
        pt = promo_t.get((r.CodeClient, r.BRAND), np.array([]))
        if len(pt) and ((pt < r.t) & (pt >= r.t - AFTER)).any():
            continue  # inside a post-promo window
        nxt = pt[pt > r.t].min() if (pt > r.t).any() else 10 ** 6
        a1 = min(r.t + AFTER, nxt - 1, p.t.max())
        wl = int(a1 - r.t + 1)
        pre = own.loc[r.t - 26:r.t - 1].rev
        if len(pre) < 8:
            continue
        oth = g[(g.index.get_level_values(0) != r.BRAND)]
        oth = oth[(oth.index.get_level_values(1) >= r.t) & (oth.index.get_level_values(1) <= a1)]
        ob = sum(g.loc[b].rev.loc[r.t - 26:r.t - 1].mean() * wl for b in oth.index.get_level_values(0).unique()
                 if len(g.loc[b].rev.loc[r.t - 26:r.t - 1]))
        exc = own.loc[r.t:a1].rev.sum() - pre.mean() * wl + oth.rev.sum() - ob
        rows.append(dict(CodeClient=r.CodeClient, BRAND=r.BRAND, channel=r.TYPE_CANAL, wl=wl, anchor_rev=r.rev,
                         excess=exc, excess_per_week=exc / wl))
    return pd.DataFrame(rows)


def main():
    p = pd.read_parquet(f'{OUT}/panel_with_baseline.parquet')
    p['base_main'] = np.where(p.lvl8.notna(), p.base_ml, p.base_lgb)
    tmax = p.t.max()
    ep = episodes(p)
    ep['a1'] = ep.a1.clip(upper=tmax)
    key = p.set_index(['CodeClient', 'BRAND', 't'])
    rows = []
    bycust = {c: g.set_index(['BRAND', 't']) for c, g in p.groupby('CodeClient')}
    for e in ep.itertuples():
        g = bycust[e.CodeClient]
        own = g.loc[e.BRAND]
        dur = own.loc[e.t0:e.t1]
        aft = own.loc[e.t1 + 1:e.a1] if e.a1 > e.t1 else own.iloc[0:0]
        oth = g[(g.index.get_level_values(0) != e.BRAND)]
        oth = oth[(oth.index.get_level_values(1) >= e.t0) & (oth.index.get_level_values(1) <= max(e.a1, e.t1)) & (~oth.promo)]
        pl = dur[dur.promo]
        mech = pl.groupby('mechanic').promo_rev.sum()
        code = pl.groupby('code').promo_rev.sum()
        r = dict(CodeClient=e.CodeClient, BRAND=e.BRAND, start=e.start, n_weeks=e.n_weeks,
                 after_weeks=len(aft), channel=dur.TYPE_CANAL.iloc[0], branch=dur.BRANCH_CODE.iloc[0],
                 zone=dur.PRICELIST_CODE.iloc[0],
                 mechanic=mech.idxmax() if mech.sum() > 0 else pl.mechanic.mode().iloc[0],
                 code=code.idxmax() if code.sum() > 0 else pl.code.mode().iloc[0],
                 scope=pl.scope.mode().iloc[0] if pl.scope.notna().any() else 'UNKNOWN',
                 has_history=bool(dur.lvl8.notna().iloc[0]),
                 rev_during=dur.rev.sum(), rev_after=aft.rev.sum(), freegoods=dur.fg_value.sum(),
                 discount=dur.disc_value.sum(), free_units=dur.free_units.sum())
        # Run-rate references (conservative): does the customer's TOTAL spend over the promo + after window
        # beat its usual pace? Pace = mean weekly revenue over ALL weeks (usual promos included),
        # 'runrate26' = 26 weeks before the episode; 'runrate_ly' = same weeks one year earlier (seasonal match).
        # Totals over the whole window net out order timing (an order moved into the promo week).
        wl = int(max(e.a1, e.t1) - e.t0 + 1)
        win_own = own.loc[e.t0:max(e.a1, e.t1)].rev.sum()
        oth_all = g[(g.index.get_level_values(0) != e.BRAND)]
        oth_all = oth_all[(oth_all.index.get_level_values(1) >= e.t0) & (oth_all.index.get_level_values(1) <= max(e.a1, e.t1))]
        for nm in ('runrate26', 'runrate_ly'):
            lo, hi = (e.t0 - 26, e.t0 - 1) if nm == 'runrate26' else (e.t0 - 52, e.t0 - 52 + wl - 1)
            pre = own.loc[lo:hi].rev
            if len(pre) < (8 if nm == 'runrate26' else max(3, wl // 2)):
                for k in ('during', 'after', 'other', 'base_during', 'net'):
                    r[f'{k}_{nm}'] = np.nan
                continue
            v = pre.mean()
            ob = 0.0
            for ob_b in oth_all.index.get_level_values(0).unique():
                ref = g.loc[ob_b].rev.loc[lo:hi]
                ob += (ref.mean() if len(ref) else 0.0) * wl
            r[f'base_during_{nm}'] = v * len(dur)
            r[f'during_{nm}'] = r['rev_during'] - v * len(dur)
            r[f'after_{nm}'] = (win_own - r['rev_during']) - v * (wl - len(dur))
            r[f'other_{nm}'] = oth_all.rev.sum() - ob
            r[f'net_{nm}'] = r[f'during_{nm}'] + r[f'after_{nm}'] + r[f'other_{nm}'] - r['freegoods']
        for nm, col in BASES.items():
            bd, ba, bo = dur[col].fillna(0).sum(), aft[col].fillna(0).sum(), oth[col].fillna(0).sum()
            r[f'during_{nm}'] = r['rev_during'] - bd
            r[f'after_{nm}'] = r['rev_after'] - ba
            r[f'other_{nm}'] = oth.rev.sum() - bo
            r[f'base_during_{nm}'] = bd
            r[f'net_{nm}'] = r[f'during_{nm}'] + r[f'after_{nm}'] + r[f'other_{nm}'] - r['freegoods']
        rows.append(r)
    E = pd.DataFrame(rows)
    P = placebo(p, bycust)
    P.to_parquet(f'{OUT}/placebo_windows.parquet', index=False)
    print('placebo windows', len(P))
    # placebo-adjusted KPI: promo window excess minus what an ordinary order window of the same customer x brand
    # gets (per window week), falling back to brand x channel, then overall
    pe = P.groupby(['CodeClient', 'BRAND']).excess_per_week.mean().rename('plc_pair')
    pn = P.groupby(['CodeClient', 'BRAND']).size().rename('plc_n')
    pb = P.groupby(['BRAND', 'channel']).excess_per_week.mean().rename('plc_bc')
    E = E.merge(pe, left_on=['CodeClient', 'BRAND'], right_index=True, how='left') \
         .merge(pn, left_on=['CodeClient', 'BRAND'], right_index=True, how='left') \
         .merge(pb, left_on=['BRAND', 'channel'], right_index=True, how='left')
    E['plc_rate'] = np.where(E.plc_n.fillna(0) >= 3, E.plc_pair, E.plc_bc).astype(float)
    E['plc_rate'] = E.plc_rate.fillna(P.excess_per_week.mean())
    E['win_weeks'] = E.n_weeks + E.after_weeks
    E['net_placebo_adj'] = E.net_runrate26 - E.plc_rate * E.win_weeks
    E['base_during_placebo_adj'] = E.base_during_runrate26  # reported subsidy uses runrate26
    E['always_on'] = E.n_weeks > LONG
    E['big_cust'] = E.CodeClient == 'CUST000059'
    E['last12'] = E.start >= LAST12
    E['year'] = E.start.dt.year
    E.to_parquet(f'{OUT}/episodes.parquet', index=False)
    E.to_csv(f'{OUT}/episodes.csv', index=False)
    print('episodes', len(E), 'always-on', E.always_on.sum(), 'no clean history', (~E.has_history).sum())

    S = summarise(E)
    with open(f'{OUT}/impact_summary.json', 'w') as f:
        json.dump(S, f, indent=1, default=str)
    print(json.dumps(S['totals'], indent=1))


def boot(vals, n=2000):
    vals = np.asarray(vals)
    if len(vals) == 0:
        return (0.0, 0.0)
    s = [vals[RNG.integers(0, len(vals), len(vals))].sum() for _ in range(n)]
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def seg_table(E, keys, min_n=10):
    out = []
    for k, g in E.groupby(keys):
        if len(g) < min_n:
            continue
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        r.update(n_episodes=len(g), n_customers=g.CodeClient.nunique(), promo_rev=g.rev_during.sum(),
                 during=g.during_main.sum(), after=g.after_main.sum(), other=g.other_main.sum(),
                 freegoods=g.freegoods.sum(), discount=g.discount.sum(), net=g.net_main.sum())
        r['net_95CI'] = boot(g.net_main.values)
        r['net_by_baseline'] = {b: float(g[f'net_{b}'].sum()) for b in BASES}
        h = g.dropna(subset=['net_runrate26'])
        r['n_with_runrate'] = len(h)
        for b in RUNRATE:
            hh = g.dropna(subset=[f'net_{b}'])
            r[f'net_{b}'] = float(hh[f'net_{b}'].sum()); r[f'net_{b}_95CI'] = boot(hh[f'net_{b}'].values)
            r[f'subsidy_{b}'] = float(min(1, hh[f'base_during_{b}'].sum() / max(hh.rev_during.sum(), 1e-9)))
            r[f'net_{b}_per100'] = 100 * r[f'net_{b}'] / max(hh.rev_during.sum(), 1e-9)
        r['net_main_same_episodes'] = float(h.net_main.sum())
        r['promo_rev_same_episodes'] = float(h.rev_during.sum())
        r['subsidy_share'] = float(min(1, g.base_during_main.sum() / max(g.rev_during.sum(), 1e-9)))
        r['net_per_100_promo_rev'] = 100 * r['net'] / max(r['promo_rev'], 1e-9)
        l12 = g[g.last12]
        r['net_last12m'] = float(l12.net_main.sum()); r['net_last12m_95CI'] = boot(l12.net_main.values)
        r['n_last12m'] = len(l12)
        out.append(r)
    return sorted(out, key=lambda x: x['net'])


def summarise(E):
    core = E[~E.always_on]
    S = {'totals': {}}
    for nm, d in [('all_episodes', E), ('short_episodes', core), ('always_on', E[E.always_on])]:
        S['totals'][nm] = dict(n=len(d), promo_rev=float(d.rev_during.sum()), during=float(d.during_main.sum()),
                               after=float(d.after_main.sum()), other=float(d.other_main.sum()),
                               freegoods=float(d.freegoods.sum()), discount=float(d.discount.sum()),
                               net=float(d.net_main.sum()), net_95CI=boot(d.net_main.values),
                               net_by_baseline={b: float(d[f'net_{b}'].sum()) for b in BASES},
                               subsidy_share=float(min(1, d.base_during_main.sum() / max(d.rev_during.sum(), 1))),
                               **{f'net_{b}': float(d[f'net_{b}'].sum()) for b in RUNRATE},
                               **{f'subsidy_{b}': float(min(1, d[f'base_during_{b}'].sum() / max(d.dropna(subset=[f'net_{b}']).rev_during.sum(), 1))) for b in RUNRATE},
                               n_runrate26=int(d.net_runrate26.notna().sum()),
                               net_main_on_runrate26_episodes=float(d[d.net_runrate26.notna()].net_main.sum()),
                               promo_rev_runrate26_episodes=float(d[d.net_runrate26.notna()].rev_during.sum()))
    S['by_brand_mech_channel'] = seg_table(core, ['BRAND', 'mechanic', 'channel'])
    S['by_brand_mech'] = seg_table(core, ['BRAND', 'mechanic'])
    S['by_code'] = seg_table(core, ['code'], min_n=15)
    S['by_mechanic'] = seg_table(core, ['mechanic'])
    S['by_scope'] = seg_table(core, ['scope'])
    S['by_channel'] = seg_table(core, ['channel'])
    S['by_year'] = seg_table(core, ['year'])
    S['always_on_by_brand'] = seg_table(E[E.always_on], ['BRAND'], min_n=1)
    S['without_CUST000059'] = seg_table(core[~core.big_cust], ['BRAND', 'mechanic', 'channel'])
    return S


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    main()
