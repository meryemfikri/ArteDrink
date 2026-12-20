"""Step 6: one combined revenue plan for the next 12 months, with no double counting, plus every other lever we
explored (kept, test-gated or dropped, with the reason).

All money MAD excl. VAT, revenue only (no cost data, never profit). Reference year = the last 12 months of data
(2017-03-01 to 2018-02-28); the plan assumes next year looks like that year (same customers, same volumes, same
calendar pattern). That is an assumption, stated on every slide that shows a total.

Levers in the base plan, each on its own segment so they can be added:
  A. MODIFY  rate cut where volume does not follow the discount (step 1 + 4): SLV, MNT, ZST wholesalers and
             MNT direct. BRZ (both channels) is moved to "test first" because Test 1 reverses it when the
             response is measured at brand level.
  B. END     VVR promotions for wholesalers (VVR x INDIRECT, mainly the 24% deal 2016_VVR33_24%).
  C. END     PP_VVR50_5+1 for direct customers.
  D. TARGET  stop the promotions the model scores below 0.4, but ONLY in segments not touched by A, B, C and
             not in PRL direct (extended): no overlap.
  E. EXTEND  PRL direct offer to the direct PRL buyers who had no PRL promotion in the last 12 months.
Range: 10,000 joint draws. Each draw resamples the 60 customers once (bootstrap, shared by B, C, D, E so the
levers move together) and draws each segment's depth response b from its 95% range (normal), floored at 0
(negative b read as "no response", as in step 4). Reported: 5th, 50th, 95th percentile, plus the floor where
every lever is at its own worst at the same time.

Also written: phased roll-out (wave 1 = test on half the wholesalers for 3 months), the controlled test design
(sample size, duration, stop-loss rule), and the other levers explored (timing, mechanic, post-promo dip,
SLV direct, FZO, free samples) with their verdict.
"""
import json
import warnings
import numpy as np
import pandas as pd
from common import lines, OUT, WORK_OUT, calendar_monthly

warnings.filterwarnings('ignore')
L12 = (pd.Timestamp('2017-03-01'), pd.Timestamp('2018-03-01'))
N_DRAWS = 10000
RNG = np.random.default_rng(2026)

A_SEGMENTS = [('SLV', 'INDIRECT'), ('MNT', 'INDIRECT'), ('ZST', 'INDIRECT'), ('MNT', 'DIRECT')]
TEST_SEGMENTS = [('BRZ', 'INDIRECT'), ('BRZ', 'DIRECT'), ('SLV', 'DIRECT')]
B_SEG = ('VVR', 'INDIRECT')
C_CODE, C_CH = 'PP_VVR50_5+1', 'DIRECT'
E_SEG = ('PRL', 'DIRECT')
SCORE_CUT = 0.4


def seg_dR(Vp, d, d_new, b):
    """Revenue change of a rate cut on the promo volume of a segment: revenue = V(1-d), V' = V exp(b (d'-d))."""
    return Vp * np.exp(b * (d_new - d)) * (1 - d_new) - Vp * (1 - d)


def main():
    cuts = pd.read_csv(f'{OUT}/reco_depth_cuts.csv')
    el = pd.read_parquet(f'{OUT}/elasticity.parquet')
    e = pd.read_parquet(f'{OUT}/episode_scores.parquet')
    for c in ['CodeClient', 'BRAND', 'channel', 'code', 'mechanic']:
        e[c] = e[c].astype(object)
    t = pd.read_parquet(f'{OUT}/model_test_predictions.parquet')
    for c in ['CodeClient', 'BRAND', 'channel', 'code', 'mechanic']:
        t[c] = t[c].astype(object)
    L = lines()
    L = L[L.date < '2018-03-01']
    l12 = L[(L.date >= L12[0]) & (L.date < L12[1])]
    custs = sorted(L.CodeClient.unique())
    cidx = {c: i for i, c in enumerate(custs)}
    nC = len(custs)
    rev12 = float(l12.rev.sum())
    give12 = float(l12.give.sum())

    # ---------- A: rate cuts ----------
    A_rows, A_draws = [], np.zeros(N_DRAWS)
    for brand, ch in A_SEGMENTS:
        r = cuts[(cuts.BRAND == brand) & (cuts.channel == ch)].iloc[0]
        if (brand, ch) == ('MNT', 'DIRECT'):           # own direct estimate unclear: brand-level response
            rb = el[(el.spec == 'A_main_BRAND') & (el.group == 'MNT')].iloc[0]
            b, lo, hi, src = rb.b, rb.lo, rb.hi, 'MNT brand level'
        else:
            b, lo, hi, src = r.b, r.b_lo, r.b_hi, r.b_source
        se = (hi - lo) / 3.92
        bd = np.maximum(RNG.normal(b, se, N_DRAWS), 0)
        g = seg_dR(r.promo_volume_l12, r.depth_now, r.depth_new, bd)
        A_draws += g
        A_rows.append(dict(lever='A', action='MODIFY: cut rate', segment=f'{brand} {ch}', brand=brand, channel=ch,
                           rate_now=r.depth_now, rate_new=r.depth_new, money_given_l12=r.money_given_l12,
                           promo_revenue_l12=r.promo_revenue_l12, customers=int(r.customers), response_source=src,
                           b=b, b_lo=lo, b_hi=hi,
                           central=float(seg_dR(r.promo_volume_l12, r.depth_now, r.depth_new, max(b, 0))),
                           worst=float(seg_dR(r.promo_volume_l12, r.depth_now, r.depth_new, max(hi, 0))),
                           p5=float(np.percentile(g, 5)), p50=float(np.percentile(g, 50)), p95=float(np.percentile(g, 95)),
                           money_given_after=float(r.money_given_l12 * r.depth_new / r.depth_now)))

    # ---------- customer bootstrap weights shared by B, C, D, E ----------
    W = RNG.multinomial(nC, np.ones(nC) / nC, size=N_DRAWS).astype(float)   # (draws, customers)

    def boot(df, col):
        v = np.zeros(nC)
        np.add.at(v, df.CodeClient.map(cidx).values, df[col].values)
        return W @ v, float(v.sum())

    e12 = e[(e.start >= L12[0]) & (e.start < L12[1])]
    # B: end VVR wholesalers
    eb = e12[(e12.BRAND == B_SEG[0]) & (e12.channel == B_SEG[1])]
    B_draws, B_point = boot(eb.assign(v=-eb.net), 'v')
    # C: end PP_VVR50_5+1 direct
    ec = e12[(e12.code == C_CODE) & (e12.channel == C_CH)]
    C_draws, C_point = boot(ec.assign(v=-ec.net), 'v')
    # D: targeting outside A/B/C/E and outside test segments
    covered = set(A_SEGMENTS) | {B_SEG, E_SEG}   # test-gated segments (SLV direct, BRZ) get targeting
    tt = t[~t.apply(lambda r: (r.BRAND, r.channel) in covered or (r.code == C_CODE and r.channel == C_CH), axis=1)]
    low = tt[tt.p_model < SCORE_CUT]
    D_draws, D_point = boot(low.assign(v=-low.net_own_only), 'v')
    D_by = low.groupby(['BRAND', 'channel']).agg(promos=('y', 'size'), money_saved=('give', 'sum'),
                                                own_net=('net_own_only', 'sum')).reset_index()
    D_by['gain'] = -D_by.own_net
    # E: extend PRL direct reach
    pr = l12[(l12.BRAND == 'PRL') & (l12.TYPE_CANAL == 'DIRECT')]
    pc = pr.groupby('CodeClient').agg(V=('V', 'sum'), give=('give', 'sum'))
    promo_share = float(pr[pr.is_promo].V.sum() / pr.V.sum())
    rate = float(pr[pr.is_promo].give.sum() / pr[pr.is_promo].V.sum())
    newc = pc[pc.give <= 0]
    extra_give = float(newc.V.sum() * promo_share * rate)
    ee = e12[(e12.BRAND == E_SEG[0]) & (e12.channel == E_SEG[1])]
    num, _ = boot(ee, 'net')
    den, _ = boot(ee, 'give')
    ret_draw = np.where(den > 0, num / np.maximum(den, 1e-9), 0)
    E_return_point = float(ee.net.sum() / ee.give.sum())
    E_draws = extra_give * ret_draw
    E_point = extra_give * E_return_point

    # D is reported but NOT added: outside the segments A, B, C already fix, the model's low-score promos are
    # few and mixed (range spans zero). The model's job in the plan is the gatekeeper for new requests.
    total = A_draws + B_draws + C_draws + E_draws
    # how much of the model's own out-of-sample targeting gain sits in the segments the rules already fix
    low_all = t[t.p_model < SCORE_CUT]
    in_fixed = low_all[low_all.apply(lambda r: (r.BRAND, r.channel) in set(A_SEGMENTS) | {B_SEG} or
                                    (r.code == C_CODE and r.channel == C_CH), axis=1)]
    model_overlap = dict(promos_low=int(len(low_all)), gain_low=float(-low_all.net_own_only.sum()),
                         money_low=float(low_all.give.sum()),
                         promos_low_in_fixed=int(len(in_fixed)), gain_in_fixed=float(-in_fixed.net_own_only.sum()),
                         money_in_fixed=float(in_fixed.give.sum()))
    pct = lambda x: dict(p5=float(np.percentile(x, 5)), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)),
                         p_positive=float((x > 0).mean()))
    A_central = sum(r['central'] for r in A_rows)
    A_worst = sum(r['worst'] for r in A_rows)
    point = A_central + B_point + C_point + E_point
    floor_all_worst = (A_worst + float(np.percentile(B_draws, 2.5)) + float(np.percentile(C_draws, 2.5)) +
                       float(np.percentile(E_draws, 2.5)))

    money_after = (sum(r['money_given_after'] for r in A_rows) - sum(r['money_given_l12'] for r in A_rows))
    money_saved = (-money_after + float(eb.give.sum()) + float(ec.give.sum()) - extra_give)

    rows = A_rows + [
        dict(lever='B', action='END', segment='VVR promotions for wholesalers (mainly the 24% deal)', brand='VVR', channel='INDIRECT',
             money_given_l12=float(eb.give.sum()), customers=int(eb.CodeClient.nunique()), central=B_point,
             **pct(B_draws)),
        dict(lever='C', action='END', segment='PP_VVR50_5+1, direct', brand='VVR', channel='DIRECT',
             money_given_l12=float(ec.give.sum()), customers=int(ec.CodeClient.nunique()), central=C_point,
             **pct(C_draws)),
        dict(lever='D', action=f'TARGET: drop promos scored < {SCORE_CUT} (reported, not added)', segment='segments not fixed by A, B, C, E',
             money_given_l12=float(low.give.sum()), customers=int(low.CodeClient.nunique()), central=D_point,
             promos=int(len(low)), promos_scored=int(len(tt)), **pct(D_draws)),
        dict(lever='E', action='EXTEND', segment='PRL offer to direct PRL buyers without it', brand='PRL',
             channel='DIRECT', customers=int(len(newc)), money_given_l12=extra_give, central=E_point,
             assumed_return=E_return_point, **pct(E_draws)),
    ]
    plan = pd.DataFrame(rows)
    plan.to_csv(f'{OUT}/plan.csv', index=False)

    # ---------- phased roll-out ----------
    # wave 1 (months 1-3): rate cuts on half of the wholesalers (randomised), ends B and C, targeting D, extension E.
    # wave 2 (months 4-12): rate cuts on all, if the stop-loss rule did not fire.
    wholesale_A = sum(r['central'] for r in A_rows if r['channel'] == 'INDIRECT')
    direct_A = A_central - wholesale_A
    phased_year1 = (wholesale_A * (0.5 * 3 + 9) / 12 + direct_A * 9 / 12 + B_point + C_point + E_point)

    # ---------- controlled test design: SLV wholesalers rate cut ----------
    s = L[(L.BRAND == 'SLV') & (L.TYPE_CANAL == 'INDIRECT')].copy()
    s['m'] = s.date.dt.to_period('M')
    mm = s.groupby(['CodeClient', 'm']).V.sum().unstack(fill_value=0)
    mm = mm.loc[:, (mm.columns >= pd.Period('2016-03', 'M'))]
    design = []
    # Group-level guardrail noise: random 15/15 splits (stratified by size: customers ranked, pairs split at random)
    # of the 30 SLV wholesalers on past windows; outcome = log(test group volume / control group volume) in the
    # window minus the same log ratio over the same months a year earlier. Its spread = what chance alone does.
    cols = mm.columns
    order = mm.sum(1).sort_values(ascending=False).index.values
    for months in (2, 3, 6):
        diffs = []
        for start in range(12, len(cols) - months + 1):
            a = mm.iloc[:, start:start + months].sum(1).reindex(order).values
            bprev = mm.iloc[:, start - 12:start - 12 + months].sum(1).reindex(order).values
            for _ in range(400):
                flip = RNG.integers(0, 2, len(order) // 2).astype(bool)
                tm = np.zeros(len(order), bool)
                tm[0::2][: len(flip)] = flip
                tm[1::2][: len(flip)] = ~flip
                cm = ~tm
                if a[tm].sum() <= 0 or a[cm].sum() <= 0 or bprev[tm].sum() <= 0 or bprev[cm].sum() <= 0:
                    continue
                diffs.append(np.log(a[tm].sum() / a[cm].sum()) - np.log(bprev[tm].sum() / bprev[cm].sum()))
        sd = float(np.std(diffs))
        design.append(dict(months=months, n_per_arm=15, sd_group_log_ratio=sd,
                           mde_volume_pct=float(np.exp(2.80 * sd) - 1),
                           chance_swing_90pct=float(np.exp(1.645 * sd) - 1)))
    sw = L[(L.BRAND == 'SLV') & (L.TYPE_CANAL == 'INDIRECT') & (L.date >= L12[0])]
    wk = sw.groupby(['CodeClient', 'week']).V.sum().unstack(fill_value=0)
    allw = pd.date_range(L12[0] - pd.Timedelta(days=L12[0].weekday()), L12[1], freq='W-MON')
    wk = wk.reindex(columns=allw, fill_value=0) > 0
    gaps = [(~wk.iloc[:, i:i + 8].any(axis=1)).mean() for i in range(0, wk.shape[1] - 8)]
    guardrail = dict(metric='share of SLV wholesalers with no SLV order in an 8-week window',
                     baseline_l12=float(np.mean(gaps)), baseline_max=float(np.max(gaps)), customers=int(wk.shape[0]))
    slv = [r for r in A_rows if r['brand'] == 'SLV'][0]
    breakeven_drop = float(1 - (1 - slv['rate_now']) / (1 - slv['rate_new']))   # volume loss that cancels the gain
    from math import comb
    p0 = guardrail['baseline_l12']
    false_alarm = 1 - sum(comb(15, i) * p0 ** i * (1 - p0) ** (15 - i) for i in range(2))
    stop_loss = dict(rule='Revert the cut if 2 or more of the 15 test accounts place no SLV order for 8 weeks '
                          '(a 30-account test cannot prove a volume change, so the stop rule watches lost accounts)',
                     silent_accounts_trigger=2, false_alarm_rate=float(false_alarm),
                     breakeven_volume_loss_pct=breakeven_drop,
                     note='mde_volume_pct and chance_swing_90pct in options are fractions (3.03 = +303%)')

    # ---------- other levers explored ----------
    cal = pd.read_csv(calendar_monthly.__globals__['os'].path.join(calendar_monthly.__globals__['DATA'], 'calendar_events.csv'))
    cal['event'] = cal.event.str.strip(); cal['date'] = pd.to_datetime(cal.date)
    rs = cal[cal.event == 'Ramadan start'].date.values; re_ = cal[cal.event == 'Ramadan end'].date.values
    adha = cal[cal.event == 'Eid al-Adha'].date.drop_duplicates().values

    def season(d):
        d = np.datetime64(d)
        for a, b in zip(rs, re_):
            if a - np.timedelta64(14, 'D') <= d <= b:
                return 'Ramadan (incl. 2 weeks before)'
        for a in adha:
            if a - np.timedelta64(21, 'D') <= d <= a:
                return 'Weeks before Eid al-Adha'
        if pd.Timestamp(d).month in (6, 7, 8):
            return 'Summer (Jun to Aug)'
        return 'Rest of year'
    e['season'] = e.start.map(season)
    seas = []
    for sname, g in e.groupby('season'):
        num, _ = boot(g, 'net'); den, _ = boot(g, 'give')
        numo, _ = boot(g, 'net_own_only')
        r_ = num / np.maximum(den, 1e-9); ro = numo / np.maximum(den, 1e-9)
        seas.append(dict(season=sname, episodes=len(g), money_given=float(g.give.sum()),
                         net=float(g.net.sum()), ret=float(g.net.sum() / g.give.sum()),
                         ret_lo=float(np.percentile(r_, 2.5)), ret_hi=float(np.percentile(r_, 97.5)),
                         own_ret=float(g.net_own_only.sum() / g.give.sum()),
                         own_lo=float(np.percentile(ro, 2.5)), own_hi=float(np.percentile(ro, 97.5))))
    seas = pd.DataFrame(seas)
    seas.to_csv(f'{OUT}/plan_timing.csv', index=False)

    E_w = pd.read_parquet(f'{WORK_OUT}/episodes.parquet')
    E_w = E_w[~E_w.always_on]
    for c in ['BRAND']:
        E_w[c] = E_w[c].astype(object)
    dip = E_w.groupby('BRAND').agg(during=('during_runrate26', 'sum'), after=('after_runrate26', 'sum')).reset_index()
    dip['after_as_share_of_during'] = dip.after / dip.during
    tot_dip = dict(during=float(E_w.during_runrate26.sum()), after=float(E_w.after_runrate26.sum()))
    dip.to_csv(f'{OUT}/plan_dip.csv', index=False)

    mech = pd.read_csv(f'{OUT}/score_channel_mech.csv')[['channel', 'mechanic', 'money_given', 'roi', 'roi_95',
                                                         'roi_own_only', 'roi_own_only_95']]

    slv_d = cuts[(cuts.BRAND == 'SLV') & (cuts.channel == 'DIRECT')].iloc[0]
    brz = cuts[cuts.BRAND == 'BRZ']
    fzo = cuts[(cuts.BRAND == 'FZO') & (cuts.channel == 'INDIRECT')].iloc[0]
    fz = el[(el.spec == 'A_main_bc') & (el.group == 'FZO_INDIRECT')].iloc[0]
    fz_gain = {k: float(seg_dR(fzo.promo_volume_l12, fzo.depth_now, fzo.depth_now + 0.05, b))
               for k, b in (('at_b', fz.b), ('at_b_lo', fz.lo))}
    nb = pd.read_csv(f'{OUT}/never_bought.csv')

    explored = [
        dict(lever='Test-gated: SLV direct rate cut 11.9% -> 8.3%', verdict='test first, not in the total',
             value=f"central +{slv_d.gain_central/1e3:.1f}k, worst {slv_d.gain_worst/1e3:.1f}k",
             why='largest pot (124k given) but its response range crosses break-even'),
        dict(lever='Test-gated: BRZ rate cuts (both channels)', verdict='test first, not in the total',
             value=f"central +{brz.gain_central.sum()/1e3:.1f}k, brand-level worst {brz.gain_worst_brand_b.sum()/1e3:.1f}k",
             why='Test 1 reverses it when the response is measured at brand level'),
        dict(lever='Deepen FZO wholesalers +5 points', verdict='dropped',
             value=f"+{fz_gain['at_b']:.0f} MAD at b, {fz_gain['at_b_lo']:.0f} at the low end",
             why='the only brand that responds, but the pot is tiny and the response vanishes with brand x year effects'),
        dict(lever='Free goods vs % discount', verdict='no gain claimed',
             value='own-brand return: discounts 2.5 to 3.5 vs free goods 1.3 to 1.8, ranges overlap',
             why='at equal depth both cost the same revenue; prefer % discount only because it is easier to target and track'),
        dict(lever='Timing (Ramadan, Eid al-Adha, summer)', verdict='see plan_timing.csv',
             value='; '.join(f"{r.season}: {r.ret:.1f} ({r.ret_lo:.1f} to {r.ret_hi:.1f})" for r in seas.itertuples()),
             why='ranges overlap: no season is reliably better, so no reallocation is counted'),
        dict(lever='Post-promo dip', verdict='already inside every net figure',
             value=f"after-weeks give back {-tot_dip['after']/tot_dip['during']:.0%} of the during-weeks lift (26-week pace)",
             why='measured, not a separate lever; spacing promos is covered by ending and targeting'),
        dict(lever='Free samples of never-bought brands', verdict='test only',
             value=f"{int(nb[nb.BRAND=='FZO'].customers_never.iloc[0])} customers never bought FZO, "
                   f"{int(nb[nb.BRAND=='VVR'].customers_never.iloc[0])} never bought VVR",
             why='no past cross-brand free goods to measure from'),
        dict(lever='Raise list prices of everyday brands', verdict='not measurable',
             value='list prices never changed in 3 years', why='a rate cut is the measurable equivalent'),
        dict(lever='Threshold placement (PP_MNT_BRZ_SLV >100 to >180 packs, Dec Y2)', verdict='dropped',
             value='9 direct customers, change coincides with SLV growth', why='cannot separate the threshold from the trend'),
    ]

    res = dict(
        window='2017-03-01 to 2018-02-28 (last 12 months), MAD excl. VAT, revenue only',
        revenue_l12=rev12, money_given_l12=give12,
        total=dict(point=point, **pct(total), floor_all_worst=floor_all_worst,
                   pct_of_revenue=point / rev12, p5_pct_of_revenue=float(np.percentile(total, 5)) / rev12,
                   money_given_change=-money_saved, money_given_change_pct=-money_saved / give12),
        levers=plan.to_dict('records'),
        A=dict(central=A_central, worst=A_worst, **pct(A_draws)),
        D_by_segment=D_by.to_dict('records'), model_overlap=model_overlap,
        E=dict(new_customers=list(newc.index), extra_money=extra_give, promo_share=promo_share, rate=rate,
               return_l12=E_return_point),
        phased=dict(year1=phased_year1, run_rate=point,
                    note='wholesaler rate cuts on half the wholesalers for months 1-3, then all; '
                         'MNT direct cut from month 4; ends, targeting and extension from month 1'),
        test_design=dict(segment='SLV wholesalers (30 customers), randomise 15 / 15, stratified by size',
                         options=design, stop_loss=stop_loss, guardrail=guardrail,
                         expected_volume_change_worst=float(slv['worst'])),
        explored=explored,
        mechanic=mech.to_dict('records'),
        dip=dict(total=tot_dip, by_brand=dip.to_dict('records')),
        timing=seas.to_dict('records'),
    )
    with open(f'{OUT}/plan.json', 'w') as f:
        json.dump(res, f, indent=1, default=str)

    pd.set_option('display.width', 250)
    print(plan[['lever', 'action', 'segment', 'money_given_l12', 'central', 'p5', 'p50', 'p95']].round(0).to_string(index=False))
    print(f"\nTOTAL point {point:,.0f}  p5 {np.percentile(total,5):,.0f}  p50 {np.percentile(total,50):,.0f}  "
          f"p95 {np.percentile(total,95):,.0f}  P(>0) {(total>0).mean():.3f}  floor {floor_all_worst:,.0f}")
    print(f"= {point/rev12:.1%} of last-12-month revenue {rev12:,.0f}; money given {give12:,.0f} -> change {-money_saved:,.0f} ({-money_saved/give12:.0%})")
    print(f"phased year 1: {phased_year1:,.0f}")
    print('model overlap', model_overlap); print('guardrail', guardrail)
    print('D by segment'); print(D_by.round(0).to_string(index=False))
    print('E', res['E'])
    print('test design', json.dumps(res['test_design'], indent=1))
    print(seas.round(2).to_string(index=False))
    print(dip.round(2).to_string(index=False), tot_dip)
    for x in explored:
        print('-', x['lever'], '|', x['verdict'], '|', x['value'])


if __name__ == '__main__':
    main()
