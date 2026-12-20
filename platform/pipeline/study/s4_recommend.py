"""Step 4: end / modify / extend recommendations, each with net incremental revenue in MAD and a range.

Window for values: the last 12 months of data (2017-03-01 to 2018-02-28), MAD excl. VAT, revenue only.

A. Brand profiles (Mohamed's "everyday vs promo-driven" idea): yearly list-value volume and packs 2015-2017,
   year-to-year variation, seasonal swing, share sold on promo, discount depth, customers per year,
   depth response (step 1) and value score (step 2).
B. MODIFY = cut the discount rate (what-if formula):
     revenue = V x (1 - d),   V' = V x exp(b x (d' - d))   (b = semi-elasticity from step 1)
   applied to the volume sold on promo in the segment, new depth d' = max(d / 2, lowest offer depth seen in the
   segment). Only where step 1 says volume does not respond enough (upper bound of b below break-even).
   Range: from b = upper 95% bound (most volume lost) to b = max(estimate, 0) (negative b read as "no response").
C. END = stop a promotion whose net incremental revenue (step 2, own brand + same-line other brands - free goods)
   is below zero with a 95% range below zero. Value of ending = - net incremental over the last 12 months
   (bootstrap over customers).
D. EXTEND = promotions worth it with a range above 1 MAD per MAD given (step 2).
E. TARGET = keep a promotion but stop giving it to customers the model scores low (step 3, out-of-sample
   predictions on the last 12 months, model trained before March 2017): money saved vs own-brand revenue lost.
F. Free samples of never-bought brands: count of customers who never bought each brand; check whether past free
   goods ever crossed brands (they did not), so the idea can only be proposed as a test.
"""
import json
import warnings
import numpy as np
import pandas as pd
from common import lines, OUT

warnings.filterwarnings('ignore')
L12 = (pd.Timestamp('2017-03-01'), pd.Timestamp('2018-03-01'))
RNG = np.random.default_rng(3)


def brand_profiles(L, elast, score_brand, score_bc):
    L = L.copy()
    L['yr'] = L.date.dt.year
    y = L[L.yr.between(2015, 2017)].groupby(['BRAND', 'yr']).agg(V=('V', 'sum'), packs=('QTE_PACK', 'sum'),
                                                                 rev=('rev', 'sum'), cust=('CodeClient', 'nunique'))
    V = y.V.unstack(); K = y.packs.unstack(); R = y.rev.unstack(); C = y.cust.unstack()
    out = pd.DataFrame(index=V.index)
    for yr in (2015, 2016, 2017):
        out[f'V_{yr}'] = V[yr]; out[f'packs_{yr}'] = K[yr]; out[f'rev_{yr}'] = R[yr]; out[f'customers_{yr}'] = C[yr]
    out['packs_cv'] = K.std(axis=1) / K.mean(axis=1)
    out['V_cv'] = V.std(axis=1) / V.mean(axis=1)
    out['V_growth_15_17'] = V[2017] / V[2015] - 1
    m = L[L.yr.between(2015, 2017)].assign(mo=L.date.dt.month).groupby(['BRAND', 'yr', 'mo']).V.sum().reset_index()
    m['r'] = m.V / m.groupby(['BRAND', 'yr']).V.transform('mean')
    si = m.groupby(['BRAND', 'mo']).r.mean().unstack()
    out['season_peak_month'] = si.idxmax(axis=1)
    out['season_peak_to_low'] = si.max(axis=1) / si.min(axis=1)
    l12 = L[(L.date >= L12[0]) & (L.date < L12[1])]
    g = l12.groupby('BRAND').agg(V12=('V', 'sum'), rev12=('rev', 'sum'), give12=('give', 'sum'),
                                 prev12=('promo_rev', 'sum'))
    out['promo_share_rev_l12'] = g.prev12 / g.rev12
    out['discount_rate_l12'] = g.give12 / g.V12
    out['money_given_l12'] = g.give12
    e = elast[elast.spec == 'A_main_BRAND'].set_index('group')
    out['b'] = e.b; out['b_lo'] = e.lo; out['b_hi'] = e.hi; out['depth_verdict'] = e.verdict
    sb = score_brand.set_index('BRAND')
    out['own_roi'] = sb.roi_own_only; out['own_roi_95'] = sb.roi_own_only_95.astype(str)
    out['net_roi'] = sb.roi; out['net_roi_95'] = sb.roi_95.astype(str); out['score'] = sb.score
    out['class'] = sb['class']

    def kind(r):
        steady = r.packs_cv < 0.15 and r.V_cv < 0.15
        no_resp = r.b_hi < 1.05
        if steady and r.promo_share_rev_l12 > 0.6:
            return 'everyday brand sold mostly on promo: discount is a subsidy'
        if r.V_growth_15_17 > 0.5 and r.promo_share_rev_l12 > 0.9:
            return 'grew with a deep promo: check where the money came from'
        if not no_resp and r.b > 1.05:
            return 'responds to discount'
        if r.promo_share_rev_l12 < 0.4:
            return 'sells without promo'
        return 'mixed'
    out['kind'] = out.apply(kind, axis=1)
    return out.reset_index()


def pick_b(elast, brand, channel):
    """Depth response for a brand x channel: own estimate if measurable, else brand, else channel."""
    def row(spec, grp):
        r = elast[(elast.spec == spec) & (elast.group == grp)]
        return None if r.empty else r.iloc[0]
    for spec, grp, src in (('A_main_bc', f'{brand}_{channel}', 'brand x channel'), ('A_main_BRAND', brand, 'brand'),
                           ('A_main_channel', channel, 'channel')):
        r = row(spec, grp)
        if r is not None and not str(r.verdict).startswith('offer barely') and r.n_pairs >= 8:
            return r, src
    return None, None


def depth_cuts(L, elast):
    l12 = L[(L.date >= L12[0]) & (L.date < L12[1]) & L.is_promo]
    seg = l12.groupby(['BRAND', 'TYPE_CANAL']).agg(Vp=('V', 'sum'), give=('give', 'sum'), rev=('rev', 'sum'),
                                                   customers=('CodeClient', 'nunique')).reset_index()
    rows = []
    for s in seg.itertuples():
        r, src = pick_b(elast, s.BRAND, s.TYPE_CANAL)
        if r is None:
            continue
        d = s.give / s.Vp
        d_new = max(d / 2, r.offer_min)
        be = -np.log(1 - d) / d
        cut_ok = r.hi < be
        def dR(b):
            v_new = s.Vp * np.exp(b * (d_new - d))
            return v_new * (1 - d_new) - s.Vp * (1 - d)
        b_c = max(r.b, 0.0)          # negative estimates read as "no response"
        b_w = max(r.hi, 0.0)         # worst case: upper 95% bound
        rb = elast[(elast.spec == 'A_main_BRAND') & (elast.group == s.BRAND)].iloc[0]
        rows.append(dict(BRAND=s.BRAND, channel=s.TYPE_CANAL, customers=s.customers, promo_volume_l12=s.Vp,
                         promo_revenue_l12=s.rev, money_given_l12=s.give, depth_now=d, depth_new=d_new,
                         b_source=src, b=r.b, b_lo=r.lo, b_hi=r.hi, breakeven_b=be, verdict=r.verdict,
                         recommend_cut=bool(cut_ok), gain_central=dR(b_c), gain_worst=dR(b_w),
                         volume_change_worst=float(np.exp(b_w * (d_new - d)) - 1),
                         brand_b_hi=rb.hi, brand_cut_ok=bool(rb.hi < be), gain_worst_brand_b=dR(max(rb.hi, 0.0)),
                         money_saved_at_same_volume=s.Vp * (d - d_new)))
    return pd.DataFrame(rows)


def boot_sum(df, col, n=2000):
    g = df.groupby('CodeClient')[col].sum().values
    if len(g) < 2:
        return (np.nan, np.nan)
    s = g[RNG.integers(0, len(g), (n, len(g)))].sum(1)
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def ends_and_extends(e, sc_bc, sc_code):
    rows = []
    l12 = e[(e.start >= L12[0]) & (e.start < L12[1])]
    for tbl, keys in ((sc_bc, ['BRAND', 'channel']), (sc_code, ['code', 'channel'])):
        for r in tbl.itertuples():
            k = {c: getattr(r, c) for c in keys}
            lo, hi = r.roi_95
            if hi < 0:
                action = 'END'
            elif lo >= 1:
                action = 'EXTEND'
            else:
                continue
            g = l12
            for c, v in k.items():
                g = g[g[c] == v]
            life = e
            for c, v in k.items():
                life = life[life[c] == v]
            rows.append(dict(level='+'.join(keys), **{c: k.get(c) for c in ['BRAND', 'code', 'channel']}, action=action,
                             n_customers=r.n_customers, n_episodes=r.n_episodes, money_given_life=r.money_given,
                             net_life=r.net, net_life_95=boot_sum(life, 'net'), roi=r.roi, roi_95=r.roi_95,
                             own_roi=r.roi_own_only, own_roi_95=r.roi_own_only_95, cannibalisation=r.other_same,
                             cannib_95=r.other_same_95,
                             money_given_l12=g.give.sum(), net_l12=g.net.sum(),
                             net_l12_95=boot_sum(g, 'net') if len(g) else (0.0, 0.0), n_l12=len(g),
                             value_of_action_l12=(-g.net.sum() if action == 'END' else np.nan),
                             value_of_action_l12_95=((-boot_sum(g, 'net')[1], -boot_sum(g, 'net')[0])
                                                     if action == 'END' and len(g) else (np.nan, np.nan))))
    return pd.DataFrame(rows)


def targeting():
    t = pd.read_parquet(f'{OUT}/model_test_predictions.parquet')
    rows = []
    for thr in (0.3, 0.4, 0.5):
        low = t[t.p_model < thr]
        rows.append(dict(threshold=thr, n_dropped=len(low), share_dropped=len(low) / len(t),
                         money_saved=low.give.sum(), own_net_lost=low.net_own_only.sum(),
                         revenue_gain_if_dropped=-low.net_own_only.sum(),
                         own_roi_dropped=low.net_own_only.sum() / low.give.sum(),
                         own_roi_kept=t[t.p_model >= thr].net_own_only.sum() / t[t.p_model >= thr].give.sum()))
    by = t.assign(low=t.p_model < 0.4).groupby(['code', 'channel']).agg(
        n=('y', 'size'), n_low=('low', 'sum'), give=('give', 'sum'),
        give_low=('give', lambda x: x[t.loc[x.index, 'p_model'] < 0.4].sum()),
        net_low=('net_own_only', lambda x: x[t.loc[x.index, 'p_model'] < 0.4].sum()),
        mean_p=('p_model', 'mean')).reset_index()
    return pd.DataFrame(rows), by[by.n >= 10].sort_values('give_low', ascending=False)


def never_bought(L):
    tot = L.groupby(['CodeClient', 'BRAND']).rev.sum().unstack().fillna(0)
    ch = L.groupby('CodeClient').TYPE_CANAL.first()
    rows = []
    for b in tot.columns:
        nb = tot.index[tot[b] <= 0]
        rows.append(dict(BRAND=b, customers_never=len(nb), direct=int((ch[nb] == 'DIRECT').sum()),
                         indirect=int((ch[nb] == 'INDIRECT').sum()), customers=list(nb)))
    return pd.DataFrame(rows)


def main():
    L = lines()
    L = L[L.date < '2018-03-01']
    el = pd.read_parquet(f'{OUT}/elasticity.parquet')
    sb = pd.read_parquet(f'{OUT}/score_brand.parquet')
    sbc = pd.read_parquet(f'{OUT}/score_brand_channel.parquet')
    scc = pd.read_parquet(f'{OUT}/score_code_channel.parquet')
    e = pd.read_parquet(f'{OUT}/episode_scores.parquet')
    for c in ['CodeClient', 'BRAND', 'channel', 'code', 'mechanic']:
        e[c] = e[c].astype(object)
    pd.set_option('display.width', 250)
    A = brand_profiles(L, el, sb, sbc)
    A.to_csv(f'{OUT}/brand_profiles.csv', index=False)
    print(A[['BRAND', 'packs_2015', 'packs_2016', 'packs_2017', 'packs_cv', 'V_cv', 'V_growth_15_17', 'customers_2015',
             'customers_2016', 'customers_2017', 'season_peak_to_low', 'promo_share_rev_l12', 'discount_rate_l12',
             'money_given_l12', 'b', 'b_hi', 'own_roi', 'net_roi', 'class', 'kind']].round(3).to_string(index=False))
    B = depth_cuts(L, el)
    B.to_csv(f'{OUT}/reco_depth_cuts.csv', index=False)
    print('\nDEPTH CUTS'); print(B.round(3).to_string(index=False))
    C = ends_and_extends(e, sbc, scc)
    C.to_csv(f'{OUT}/reco_end_extend.csv', index=False)
    print('\nEND / EXTEND'); print(C.round(2).to_string(index=False))
    T, Tb = targeting()
    T.to_csv(f'{OUT}/reco_targeting.csv', index=False)
    Tb.to_csv(f'{OUT}/reco_targeting_by_code.csv', index=False)
    print('\nTARGETING'); print(T.round(2).to_string(index=False)); print(Tb.head(12).round(2).to_string(index=False))
    N = never_bought(L)
    N.to_csv(f'{OUT}/never_bought.csv', index=False)
    print('\nNEVER BOUGHT'); print(N[['BRAND', 'customers_never', 'direct', 'indirect']].to_string(index=False))
    fg = L[L.QTE_GRATUIT > 0]
    print('free-goods lines', len(fg))


if __name__ == '__main__':
    main()
