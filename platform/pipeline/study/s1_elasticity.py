"""Step 1: how volume responds to the discount (price elasticity), per brand, channel and brand x channel.

The discount is a price cut: price paid = list price x (1 - d). List prices never change in the data,
so the only price variation is the discount.

Trap: a customer's OWN discount follows its order (thresholds: "9% above 5 packs", "10+1"), so big orders get
discounts BECAUSE they are big. Regressing volume on the own discount measures the threshold, not the response.
Main design: the OFFER in force = average discount depth that OTHER customers of the same brand x channel got
on their promo lines that month (leave-one-out). It moves when ArteDrink changes its offers (e.g. 9% -> 13%,
new 24% deal) and not when this customer orders more.

Model (Poisson with fixed effects, pyfixest.fepois, SE clustered by customer, 60 clusters):
  E[V_ibm] = exp( a_pair + b_brand x offer_depth_bcm + brand x month-of-year + year + Ramadan/Eid/pre-Adha shares )
  V = list-value volume of the customer x brand in the month (zero months included from the pair's first purchase)
b = semi-elasticity: +1 point of offer depth -> about b % more volume.
Price elasticity at the brand's mean discount d: e = -b x (1 - d)   (dlnV / dln price).
Revenue break-even: a discount d raises revenue only if b > -ln(1 - d) / d  (about 1.05 at 10%), i.e. |e| > ~1.
Implied revenue return per MAD given: ROI(d) = ((1 - d) - exp(-b d)) / d   (vs no discount at all).

Robustness: (A) main; (A0) common seasonality only; (B) brand x year fixed effects (only within-year changes in offers);
(C) offer = leave-one-out rate over ALL lines (promo or not); (D) without CUST000059; (E) naive own-discount
regression at order level, to show the threshold bias.
Association from historical data, not proven causation.
"""
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import lines, calendar_monthly, OUT

warnings.filterwarnings('ignore')


def monthly_panel(L):
    L = L[L.month < '2018-03-01'].copy()
    L['V_p'] = L.V * L.is_promo
    L['give_p'] = L.give * L.is_promo
    agg = L.groupby(['CodeClient', 'BRAND', 'month']).agg(
        V=('V', 'sum'), rev=('rev', 'sum'), give=('give', 'sum'), packs=('QTE_PACK', 'sum'),
        V_promo=('V_p', 'sum'), give_promo=('give_p', 'sum')).reset_index()
    cattr = L.groupby('CodeClient').agg(channel=('TYPE_CANAL', 'first'), branch=('BRANCH_CODE', 'first'))
    months = pd.date_range(L.month.min(), L.month.max(), freq='MS')
    first = agg.groupby(['CodeClient', 'BRAND']).month.min()
    grid = pd.concat([pd.DataFrame({'CodeClient': c, 'BRAND': b, 'month': months[months >= m0]})
                      for (c, b), m0 in first.items()], ignore_index=True)
    P = grid.merge(agg, on=['CodeClient', 'BRAND', 'month'], how='left')
    num = ['V', 'rev', 'give', 'packs', 'V_promo', 'give_promo']
    P[num] = P[num].fillna(0.0)
    P = P.merge(cattr, left_on='CodeClient', right_index=True)
    assert len(P) == len(grid)
    # leave-one-out offer depth: other customers, same brand x channel x month
    tot = P.groupby(['BRAND', 'channel', 'month'])[['V', 'give', 'V_promo', 'give_promo']].transform('sum')
    oV_p, og_p = tot.V_promo - P.V_promo, tot.give_promo - P.give_promo
    oV, og = tot.V - P.V, tot.give - P.give
    P['offer_depth'] = np.where(oV_p > 50, og_p / oV_p.where(oV_p > 50), np.nan)   # depth on others' promo lines
    P['offer_rate_all'] = np.where(oV > 50, og / oV.where(oV > 50), np.nan)        # others' rate on all lines
    P['own_d'] = np.where(P.V > 0, P.give / P.V.where(P.V > 0), np.nan)
    P['pair'] = P.CodeClient + '_' + P.BRAND
    P['bc'] = P.BRAND + '_' + P.channel
    cal = calendar_monthly(pd.Series(months))
    P = P.merge(cal, on='month', how='left')
    return P


def fit(P, slope_by, fe='pair + bm + year', yvar='V', calendar=True):
    """Poisson pseudo-likelihood with fixed effects (pyfixest.fepois), SE clustered by customer."""
    import pyfixest as pf
    d = P.dropna(subset=['offer']).copy()
    d = d[d.groupby('pair')[yvar].transform('sum') > 0]  # pairs never buying carry no information
    d[yvar] = d[yvar].clip(lower=0)  # a few net-return months
    d['bm'] = d.BRAND + '_' + d.moy.astype(str)
    d['by'] = d.BRAND + '_' + d.year.astype(str)
    levels = sorted(d[slope_by].unique())
    names = {}
    for i, lv in enumerate(levels):
        names[lv] = f'x{i}'
        d[f'x{i}'] = d.offer * (d[slope_by] == lv)
    xs = ' + '.join(names.values())
    cal = ' + ramadan_share + pre_ramadan_share + eid_fitr_share + pre_adha_share' if calendar else ''
    m = pf.fepois(f'{yvar} ~ {xs}{cal} | {fe}', data=d, vcov={'CRV1': 'CodeClient'})
    tb = m.tidy()
    out = []
    for lv in levels:
        sub = d[d[slope_by] == lv]
        r = tb.loc[names[lv]]
        out.append(dict(group=lv, b=r['Estimate'], se=r['Std. Error'], lo=r['2.5%'], hi=r['97.5%'],
                        n_obs=int(len(sub)), n_pairs=int(sub.pair.nunique()), n_customers=int(sub.CodeClient.nunique()),
                        offer_mean=float(sub.offer.mean()), offer_sd=float(sub.offer.std()),
                        offer_min=float(sub.offer.min()), offer_max=float(sub.offer.max()),
                        # within-pair spread of the offer: what actually identifies b
                        offer_within_sd=float((sub.offer - sub.groupby('pair').offer.transform('mean')).std())))
    return pd.DataFrame(out), m


def implied(b, d):
    roi = ((1 - d) - np.exp(-b * d)) / d
    return roi


def describe(t, P, by):
    # mean actual discount (all lines) per group, for elasticity and implied ROI at today's level
    w = P[P.month >= '2017-03-01'].groupby(by).agg(V=('V', 'sum'), give=('give', 'sum'))
    dnow = (w.give / w.V).rename('d_last12')
    t = t.merge(dnow, left_on='group', right_index=True, how='left')
    t['elasticity'] = -t.b * (1 - t.d_last12)
    t['elasticity_lo'] = -t.hi * (1 - t.d_last12)
    t['elasticity_hi'] = -t.lo * (1 - t.d_last12)
    t['breakeven_b'] = -np.log(1 - t.d_last12) / t.d_last12
    t['roi_implied'] = implied(t.b, t.d_last12)
    t['roi_implied_lo'] = implied(t.lo, t.d_last12)
    t['roi_implied_hi'] = implied(t.hi, t.d_last12)
    # verdict only where the range is informative
    def verdict(r):
        if r.offer_within_sd < 0.01 or r.n_pairs < 8:
            return 'offer barely changed: cannot measure'
        if r.lo > r.breakeven_b:
            return 'responds: deeper discount pays back in revenue'
        if r.hi < r.breakeven_b:
            return 'does not respond enough: deeper discount loses revenue'
        return 'unclear'
    t['verdict'] = t.apply(verdict, axis=1)
    return t


def naive_own(L):
    """Order-level: log V on own effective discount, pair fixed effects (demeaned OLS). Shows the threshold bias."""
    o = L[L.month < '2018-03-01'].groupby(['NUMERO_FACTURE', 'CodeClient', 'BRAND']).agg(
        V=('V', 'sum'), give=('give', 'sum')).reset_index()
    o = o[o.V > 0]
    o['d'] = o.give / o.V
    o['lv'] = np.log(o.V)
    res = []
    for b, g in o.groupby('BRAND'):
        g = g.copy()
        for c in ('lv', 'd'):
            g[c + '_w'] = g[c] - g.groupby('CodeClient')[c].transform('mean')
        m = sm.OLS(g.lv_w, g.d_w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.CodeClient)[0]})
        res.append(dict(group=b, b_naive=m.params.iloc[0], lo=m.conf_int().iloc[0, 0], hi=m.conf_int().iloc[0, 1],
                        n_orders=len(g)))
    return pd.DataFrame(res)


def main():
    L = lines()
    P = monthly_panel(L)
    P.to_parquet(f'{OUT}/monthly_panel.parquet', index=False)
    print('monthly panel', P.shape, 'pairs', P.pair.nunique(), 'offer missing', P.offer_depth.isna().mean().round(3))
    res = {}
    P['offer'] = P.offer_depth
    for by in ('BRAND', 'channel', 'bc'):
        t, m = fit(P, by)  # main: pair + brand x month-of-year + year FE + calendar shares
        t = describe(t, P, by)
        res[f'A_main_{by}'] = t
        print('\n== A main, by', by); print(t[['group', 'b', 'lo', 'hi', 'n_obs', 'n_pairs', 'offer_mean', 'offer_within_sd',
                                            'd_last12', 'elasticity', 'breakeven_b', 'roi_implied', 'verdict']].round(3).to_string())
    # robustness on brand
    t, _ = fit(P, 'BRAND', fe='pair + moy + year'); res['A0_common_seasonality'] = describe(t, P, 'BRAND')
    t, _ = fit(P, 'BRAND', fe='pair + bm + by'); res['B_brand_year_FE'] = describe(t, P, 'BRAND')
    P['offer'] = P.offer_rate_all
    t, _ = fit(P, 'BRAND'); res['C_offer_all_lines'] = describe(t, P, 'BRAND')
    P['offer'] = P.offer_depth
    t, _ = fit(P[P.CodeClient != 'CUST000059'], 'BRAND'); res['D_without_CUST59'] = describe(t, P, 'BRAND')
    t, _ = fit(P, 'BRAND', yvar='packs'); res['F_packs_volume'] = describe(t, P, 'BRAND')
    for k in ('A0_common_seasonality', 'B_brand_year_FE', 'C_offer_all_lines', 'D_without_CUST59', 'F_packs_volume'):
        print('\n==', k); print(res[k][['group', 'b', 'lo', 'hi', 'n_obs', 'verdict']].round(3).to_string())
    nv = naive_own(L)
    res['E_naive_own_discount'] = nv
    print('\n== E naive own discount (order level)'); print(nv.round(3).to_string())
    allt = []
    for k, t in res.items():
        t = t.copy(); t.insert(0, 'spec', k); allt.append(t)
    T = pd.concat(allt, ignore_index=True)
    T.to_csv(f'{OUT}/elasticity.csv', index=False)
    T.to_parquet(f'{OUT}/elasticity.parquet', index=False)


if __name__ == '__main__':
    main()
