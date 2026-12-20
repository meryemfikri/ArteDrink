"""Step 2: promotion value score (0 to 1) per promotion episode and per promotion.

Episode (from work/out/episodes.parquet): consecutive promo weeks of one customer x brand (gaps <= 2 weeks
merged), plus up to 4 weeks after (cut at the pair's next promo). Always-on runs (> 12 weeks) are excluded:
they have no promo-free reference and behave like a permanent price.

Reference ("usual pace", conservative, consistent with step 1): the pair's average weekly revenue over the
26 weeks before the episode, ALL weeks (its normal promos included). Totals over promo + after window net out
orders that are only moved into the promo week (the post-promo dip is inside the window).
Anchoring correction ("placebo"): any window that starts on an order beats the average pace, promo or not.
We measure that excess on the same pair's ordinary orders without promo (placebo windows) and subtract it.

Per episode (MAD excl. VAT, revenue only):
  own   = [own-brand revenue over the window - pace x window weeks] - placebo own excess per week x window weeks
  other = same for the customer's other brands (negative = cannibalisation), placebo-adjusted the same way
  net incremental revenue = own + other - free goods value   (brief's definition; % discounts already in revenue)
  money given = discount + free goods value
  ROI = net incremental revenue / money given  (MAD of extra revenue per MAD given away)

Score (transparent rule): score = clip(ROI, 0, 2) / 2
  0   = brings no extra revenue (or loses some)       -> class "useless"  (ROI <= 0)
  0.5 = each MAD given brings back 1 MAD of extra revenue
  1   = each MAD given brings back 2 MAD or more        -> class "worth it" (ROI >= 1); between: "weak"
Episodes are too noisy one by one (median money given 49 MAD vs revenue swings of thousands), so the score that
drives decisions is computed per PROMOTION (code x channel, and brand x channel x mechanic): ROI = sum(net) /
sum(money given), 95% range by bootstrap over customers. A class is only "certain" if its range agrees.
Alternative reference shown for Test 1: promo-free ML hybrid baseline (work/, upper bound).
"""
import json
import warnings
import numpy as np
import pandas as pd
from common import WORK_OUT, OUT

warnings.filterwarnings('ignore')
AFTER, PRE, MIN_PRE = 4, 26, 8
RNG = np.random.default_rng(11)


def load():
    p = pd.read_parquet(f'{WORK_OUT}/panel_with_baseline.parquet')
    for c in ['CodeClient', 'BRAND', 'TYPE_CANAL', 'code', 'mechanic']:
        p[c] = p[c].astype(object)
    E = pd.read_parquet(f'{WORK_OUT}/episodes.parquet')
    for c in ['CodeClient', 'BRAND', 'channel', 'mechanic', 'code', 'scope', 'zone']:
        E[c] = E[c].astype(object)
    wk = p[['week', 't']].drop_duplicates().set_index('week').t
    E['t0'] = E.start.map(wk).astype(int)
    E['t1'] = E.t0 + E.n_weeks - 1
    E['a1'] = E.t1 + E.after_weeks
    return p, E


class Pace:
    """Dense weekly revenue per customer x brand with a SEASONALLY ADJUSTED, SYMMETRIC usual pace: mean weekly revenue over the
    26 weeks before the window and the 26 weeks after it (window excluded, all weeks incl. normal promos).
    A trailing-only pace is biased by brand trends (PRL and SLV grew, BRZ shrank): symmetric cancels a linear trend.
    If fewer than 4 weeks exist after the window (end of data), the 26 weeks before are used alone (flagged)."""

    def __init__(self, p, seasonal=True):
        self.T = int(p.t.max()) + 1
        self.rev, self.first, self.act = {}, {}, {}
        # brand x month-of-year seasonal index (mean of monthly revenue / that year's monthly mean, years 2015-2017)
        q = p.assign(yr=p.week.dt.year)
        q = q[(q.yr >= 2015) & (q.yr <= 2017)].groupby(['BRAND', 'yr', 'month']).rev.sum().reset_index()
        q['r'] = q.rev / q.groupby(['BRAND', 'yr']).rev.transform('mean')
        self.season_index = q.groupby(['BRAND', 'month']).r.mean().unstack()
        month_of_t = p.drop_duplicates('t').set_index('t').month.reindex(range(self.T)).ffill().values.astype(int)
        self.idx = {b: (self.season_index.loc[b].reindex(range(1, 13)).values[month_of_t - 1] if seasonal
                        else np.ones(self.T)) for b in self.season_index.index}
        for (c, b), g in p.groupby(['CodeClient', 'BRAND']):
            a = np.zeros(self.T)
            a[g.t.values.astype(int)] = g.rev.values
            self.rev[(c, b)] = a
            self.first[(c, b)] = int(g.t.min())
        self.brands = p.groupby('CodeClient').BRAND.unique().to_dict()

    def ref(self, key, t0, a1):
        """Reference weeks, deseasonalised (revenue / brand seasonal index)."""
        a, f, ix = self.rev[key], self.first[key], self.idx[key[1]]
        lo = max(f, t0 - PRE)
        pre = a[lo:t0] / ix[lo:t0]
        hi = min(self.T, a1 + 1 + PRE)
        post = a[a1 + 1:hi] / ix[a1 + 1:hi]
        return pre, post

    def expected(self, key, ref, t0, a1):
        """Usual pace x the brand's seasonal index over the window weeks."""
        return (ref.mean() if len(ref) else 0.0) * self.idx[key[1]][t0:a1 + 1].sum()

    def excess(self, c, b, t0, a1, act=None, symmetric=True):
        wl = a1 - t0 + 1
        pre, post = self.ref((c, b), t0, a1)
        if len(pre) < MIN_PRE:
            return None
        sym = symmetric and len(post) >= 4
        ref = np.concatenate([pre, post]) if sym else pre
        own = self.rev[(c, b)][t0:a1 + 1].sum() - self.expected((c, b), ref, t0, a1)
        oth = oth_same = 0.0
        for b2 in self.brands[c]:
            if b2 == b or self.first[(c, b2)] > a1:
                continue
            pr2, po2 = self.ref((c, b2), t0, a1)
            r2 = np.concatenate([pr2, po2]) if sym else pr2
            x = self.rev[(c, b2)][t0:a1 + 1].sum() - self.expected((c, b2), r2, t0, a1)
            oth += x
            if act is not None and act.get(b2) == act.get(b):
                oth_same += x
        return own, oth, oth_same, wl, sym


def placebo_windows(p, pace, act):
    rows = []
    tmax = p.t.max()
    promo_t = p[p.promo].groupby(['CodeClient', 'BRAND']).t.apply(np.array).to_dict()
    for r in p[(~p.promo) & (p.rev > 0)].itertuples():
        pt = promo_t.get((r.CodeClient, r.BRAND), np.array([]))
        if len(pt) and ((pt < r.t) & (pt >= r.t - AFTER)).any():
            continue
        nxt = pt[pt > r.t].min() if (pt > r.t).any() else 10 ** 6
        a1 = int(min(r.t + AFTER, nxt - 1, tmax))
        x = pace.excess(r.CodeClient, r.BRAND, int(r.t), a1, act)
        if x is None:
            continue
        rows.append(dict(CodeClient=r.CodeClient, BRAND=r.BRAND, channel=r.TYPE_CANAL, wl=x[3], sym=x[4],
                         own_pw=x[0] / x[3], oth_pw=x[1] / x[3], oths_pw=x[2] / x[3]))
    return pd.DataFrame(rows)


def boot_ratio(df, num, den, by='CodeClient', n=1000):
    """95% range of sum(num)/sum(den), resampling customers."""
    g = df.groupby(by)[[num, den]].sum()
    if len(g) < 2:
        return (np.nan, np.nan)
    a, b = g[num].values, g[den].values
    idx = RNG.integers(0, len(g), (n, len(g)))
    s = a[idx].sum(1) / np.maximum(b[idx].sum(1), 1e-9)
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def boot_sum(df, col, by='CodeClient', n=1000):
    g = df.groupby(by)[col].sum().values
    if len(g) < 2:
        return (np.nan, np.nan)
    s = g[RNG.integers(0, len(g), (n, len(g)))].sum(1)
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def score(roi):
    return np.clip(roi, 0, 2) / 2


def klass(roi):
    return np.where(roi <= 0, 'useless', np.where(roi < 1, 'weak', 'worth it'))


def segment_table(e, keys, min_eps=10, min_cust=4):
    rows = []
    for k, g in e.groupby(keys):
        if len(g) < min_eps or g.CodeClient.nunique() < min_cust:
            continue
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        give = g.give.sum()
        r.update(n_episodes=len(g), n_customers=g.CodeClient.nunique(), first=str(g.start.min().date()),
                 last=str(g.start.max().date()), promo_rev=g.rev_during.sum(), money_given=give,
                 discount=g.discount.sum(), freegoods=g.freegoods.sum(),
                 own=g.own.sum(), other=g.other.sum(), other_same=g.other_same.sum(), net=g.net.sum(),
                 own_roi_95=boot_ratio(g, 'own', 'give'), other_95=boot_sum(g, 'other'), net_95=boot_sum(g, 'net'),
                 roi=g.net.sum() / give if give > 0 else np.nan, roi_95=boot_ratio(g, 'net', 'give'),
                 net_ml=g.net_main.sum(), roi_ml=g.net_main.sum() / give if give > 0 else np.nan,
                 roi_ml_95=boot_ratio(g, 'net_main', 'give'),
                 roi_own_only=g.net_own_only.sum() / give if give > 0 else np.nan,
                 roi_own_only_95=boot_ratio(g, 'net_own_only', 'give'),
                 roi_all_brands=g.net_all_brands.sum() / give if give > 0 else np.nan,
                 roi_no_fg_term=g.net_no_fg_term.sum() / give if give > 0 else np.nan,
                 other_same_95=boot_sum(g, 'other_same'),
                 avg_rate=float(g.give.sum() / (g.rev_during.sum() + g.discount.sum() + g.freegoods.sum())),
                 net_last12=g[g.start >= '2017-03-01'].net.sum(), give_last12=g[g.start >= '2017-03-01'].give.sum())
        r['score'] = float(score(r['roi']))
        r['score_95'] = (float(score(r['roi_95'][0])), float(score(r['roi_95'][1])))
        r['class'] = str(klass(r['roi']))
        lo, hi = r['roi_95']
        r['class_certain'] = bool((hi <= 0) or (lo > 0 and ((hi < 1) or lo >= 1)))
        # same verdict under the optimistic promo-free reference?
        r['class_ml'] = str(klass(r['roi_ml']))
        r['class_own_only'] = str(klass(r['roi_own_only']))
        r['class_all_brands'] = str(klass(r['roi_all_brands']))
        r['cannib'] = ('cannibalises' if r['other_same_95'][1] < 0 else
                       'lifts other brands' if r['other_same_95'][0] > 0 else 'not measurable')
        rows.append(r)
    T = pd.DataFrame(rows)
    return T.sort_values('net') if len(T) else T


def main():
    p, E = load()
    pace = Pace(p)
    act = {'BRZ': 'EAU', 'MNT': 'EAU', 'PRL': 'EAU', 'SLV': 'EAU', 'VVR': 'EAU', 'FZO': 'SOD', 'ZST': 'SOD'}
    e = E[~E.always_on].copy()
    res = [pace.excess(r.CodeClient, r.BRAND, int(r.t0), int(max(r.a1, r.t1)), act) for r in e.itertuples()]
    e['has_pace'] = [x is not None for x in res]
    e['own_raw'] = [x[0] if x else np.nan for x in res]
    e['oth_raw'] = [x[1] if x else np.nan for x in res]
    e['oths_raw'] = [x[2] if x else np.nan for x in res]
    e['symmetric'] = [x[4] if x else False for x in res]
    e['wl'] = (np.maximum(e.a1, e.t1) - e.t0 + 1).astype(int)
    P = placebo_windows(p, pace, act)
    P.to_parquet(f'{OUT}/placebo_windows_split.parquet', index=False)
    print('placebo windows', len(P), 'mean own excess/week', round(P.own_pw.mean(), 1),
          'other', round(P.oth_pw.mean(), 1), 'symmetric share', round(P.sym.mean(), 2))
    pair = P.groupby(['CodeClient', 'BRAND']).agg(n=('own_pw', 'size'), po=('own_pw', 'mean'), pt=('oth_pw', 'mean'),
                                                  ps=('oths_pw', 'mean'))
    bc = P.groupby(['BRAND', 'channel']).agg(bo=('own_pw', 'mean'), bt=('oth_pw', 'mean'), bs=('oths_pw', 'mean'))
    e = e.merge(pair, left_on=['CodeClient', 'BRAND'], right_index=True, how='left') \
         .merge(bc, left_on=['BRAND', 'channel'], right_index=True, how='left')
    use_pair = e.n.fillna(0) >= 3
    e['plc_own'] = np.where(use_pair, e.po, e.bo)
    # other brands: anchoring measured per CUSTOMER over all its placebo windows (any brand). Pair-level means
    # of other-brand totals from 3-10 windows are far too noisy (one big multi-brand order swings them).
    cu = P.groupby('CodeClient').agg(cn=('oth_pw', 'size'), ct=('oth_pw', 'mean'), cs=('oths_pw', 'mean'))
    ch = P.groupby('channel').agg(ht=('oth_pw', 'mean'), hs=('oths_pw', 'mean'))
    e = e.merge(cu, left_on='CodeClient', right_index=True, how='left').merge(ch, left_on='channel', right_index=True, how='left')
    use_cust = e.cn.fillna(0) >= 10
    e['plc_oth'] = np.where(use_cust, e.ct, e.ht)
    e['plc_oths'] = np.where(use_cust, e.cs, e.hs)
    e['plc_own'] = e.plc_own.fillna(P.own_pw.mean())
    e['plc_oth'] = e.plc_oth.fillna(P.oth_pw.mean())
    e['plc_oths'] = e.plc_oths.fillna(P.oths_pw.mean())
    e['own'] = e.own_raw - e.plc_own * e.wl
    e['other'] = e.oth_raw - e.plc_oth * e.wl
    e['other_same'] = e.oths_raw - e.plc_oths * e.wl
    e['give'] = e.discount + e.freegoods
    # main: cannibalisation = other brands of the SAME business line (water <-> water, soda <-> soda);
    # other-line brands only add noise from co-ordering (one invoice carries several brands)
    e['net'] = e.own + e.other_same - e.freegoods
    e['net_own_only'] = e.own - e.freegoods
    e['net_all_brands'] = e.own + e.other - e.freegoods
    e['net_no_fg_term'] = e.own + e.other_same
    e = e[e.has_pace & (e.give > 0)].copy()
    e['roi'] = e.net / e.give
    e['score'] = score(e.roi)
    e['klass'] = klass(e.roi)
    e['roi_ml'] = e.net_main / e.give
    print('scored episodes', len(e), 'of', (~E.always_on).sum(), 'short episodes')
    print('total: money given', round(e.give.sum()), 'own', round(e.own.sum()), 'other same line', round(e.other_same.sum()),
          'other all', round(e.other.sum()),
          'free goods', round(e.freegoods.sum()), 'net', round(e.net.sum()), 'ROI', round(e.net.sum() / e.give.sum(), 2),
          'range', [round(x, 2) for x in boot_ratio(e, 'net', 'give')])
    print('ML reference: net', round(e.net_main.sum()), 'ROI', round(e.net_main.sum() / e.give.sum(), 2))
    print('episode classes', e.klass.value_counts().to_dict())
    keep = ['CodeClient', 'BRAND', 'channel', 'branch', 'zone', 'mechanic', 'code', 'scope', 'start', 'year', 'n_weeks',
            'after_weeks', 'wl', 'rev_during', 'rev_after', 'discount', 'freegoods', 'free_units', 'give', 'own_raw',
            'oth_raw', 'oths_raw', 'symmetric', 'plc_own', 'plc_oth', 'plc_oths', 'own', 'other', 'other_same', 'net', 'net_own_only', 'net_all_brands', 'net_no_fg_term', 'roi', 'score', 'klass', 'net_main', 'roi_ml',
            'big_cust', 'last12', 't0', 't1', 'a1']
    e[keep].to_parquet(f'{OUT}/episode_scores.parquet', index=False)
    e[keep].to_csv(f'{OUT}/episode_scores.csv', index=False)
    S = {}
    for nm, keys, mn in [('code_channel', ['code', 'channel'], 10), ('brand_channel_mech', ['BRAND', 'channel', 'mechanic'], 10),
                         ('brand_channel', ['BRAND', 'channel'], 10), ('brand', ['BRAND'], 10),
                         ('channel_mech', ['channel', 'mechanic'], 10)]:
        T = segment_table(e, keys, min_eps=mn)
        S[nm] = T
        T.to_csv(f'{OUT}/score_{nm}.csv', index=False)
        T.to_parquet(f'{OUT}/score_{nm}.parquet', index=False)
    pd.set_option('display.width', 250)
    cols = ['n_episodes', 'n_customers', 'money_given', 'own', 'other_same', 'other_same_95', 'net', 'roi', 'roi_95',
            'score', 'class', 'class_certain', 'roi_own_only', 'roi_all_brands', 'roi_ml', 'cannib']
    for nm in ('brand', 'brand_channel', 'channel_mech', 'brand_channel_mech', 'code_channel'):
        T = S[nm]
        print('\n==', nm)
        print(T[[c for c in T.columns if c in ('code', 'BRAND', 'channel', 'mechanic')] + cols].round(2).to_string())


if __name__ == '__main__':
    main()
