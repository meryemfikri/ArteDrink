"""Export step: the small tables the platform reads, into <out>/platform/ (env DQ_PLATFORM).

The platform reads nothing else. These tables are aggregates and model outputs derived from the
confidential case data: keep them on the team's machines, never in a public repository.

Writes:
  cube.parquet              revenue, promo revenue, discounts, free goods, list-value volume by
                            year x month x brand x channel x customer x branch x zone x promotion type
  customers.parquet         one row per customer: channel, size tier, promo dependency tier
  pair_state.parquet        each customer x brand as of the last week of data: the model's input features
  promo_templates.parquet   each promotion code as used on a brand x channel: type, scope, depth, threshold
  meta.json                 when and from what the results were built
  + copies of the work/ and study/ outputs listed in COPY
"""
import hashlib
import json
import os
import shutil
import sys
import time
import numpy as np
import pandas as pd

WORK = os.environ['DQ_WORK_OUT']
STUDY = os.environ['DQ_STUDY_OUT']
DATA = os.environ['DQ_DATA']
OUT = os.environ['DQ_PLATFORM']
os.makedirs(OUT, exist_ok=True)

COPY = {
    WORK: ['app/episodes_app.parquet', 'app/episode_weeks.parquet', 'app/pair_year.parquet', 'app/overview.json',
           'test2_model_vs_rules.json', 'candidates_test1.csv', 'prep_log.txt'],
    STUDY: ['elasticity.csv', 'brand_profiles.csv', 'score_brand.csv', 'score_brand_channel.csv', 'score_code_channel.csv',
            'score_channel_mech.csv', 'reco_depth_cuts.csv', 'reco_end_extend.csv', 'reco_targeting.csv',
            'reco_targeting_by_code.csv', 'never_bought.csv', 'model_results.json', 'promo_worth_model.txt',
            'promo_worth_model_categories.json', 'model_test_predictions.parquet', 'plan.csv', 'plan.json',
            'plan_timing.csv', 'plan_dip.csv', 'test1_headline.json'],
}


def cube():
    L = pd.read_parquet(f'{WORK}/lines_clean.parquet')
    L['year'] = L.date.dt.year
    L['month'] = L.date.dt.month
    L['V'] = L.rev + L.disc_value + L.fg_value
    keys = ['year', 'month', 'BRAND', 'ACTIVITE', 'TYPE_CANAL', 'CodeClient', 'BRANCH_CODE', 'PRICELIST_CODE', 'mechanic']
    for k in keys:
        if L[k].dtype != 'int64' and L[k].dtype != 'int32':
            L[k] = L[k].astype(str)
    C = L.groupby(keys, dropna=False).agg(rev=('rev', 'sum'), promo_rev=('promo_rev', 'sum'), discount=('disc_value', 'sum'),
                                         free_goods=('fg_value', 'sum'), V=('V', 'sum'), packs=('QTE_PACK', 'sum'),
                                         free_units=('QTE_GRATUIT', 'sum'), lines=('rev', 'size'),
                                         invoices=('NUMERO_FACTURE', 'nunique')).reset_index()
    C.to_parquet(f'{OUT}/cube.parquet', index=False)
    return L, C


def customers():
    E = pd.read_parquet(f'{WORK}/app/episodes_app.parquet')
    py = pd.read_parquet(f'{WORK}/app/pair_year.parquet')
    c = py.groupby('CodeClient').agg(channel=('TYPE_CANAL', 'first'), size_tier=('size_tier', 'first'),
                                     dependency_tier=('dependency_tier', 'first'), rev=('rev', 'sum'),
                                     promo_rev=('promo_rev', 'sum')).reset_index()
    c['big_cust'] = c.CodeClient.isin(E[E.big_cust].CodeClient.unique())
    c.to_parquet(f'{OUT}/customers.parquet', index=False)


def pair_state():
    """Model inputs for a promotion that would start the week after the data ends (same logic as s3_model.features)."""
    p = pd.read_parquet(f'{WORK}/panel_with_baseline.parquet')
    for c in ['CodeClient', 'BRAND', 'TYPE_CANAL', 'PRICELIST_CODE']:
        p[c] = p[c].astype(str)
    f = pd.read_parquet(f'{STUDY}/model_features.parquet')
    for c in ['CodeClient', 'BRAND', 'zone', 'branch', 'channel']:
        f[c] = f[c].astype(str)
    t0 = int(p.t.max()) + 1
    cust = {c: g for c, g in p.groupby('CodeClient')}
    rows = []
    for (c, b), g in p.groupby(['CodeClient', 'BRAND']):
        g = g.set_index('t').sort_index()
        pre = g.loc[t0 - 26:t0 - 1]
        last = g.iloc[-1]
        ot = g.index[g.rev > 0]
        pt = g.index[g.promo]
        cg = cust[c]
        cpre = cg[(cg.t >= t0 - 26) & (cg.t < t0)]
        ep = f[(f.CodeClient == c) & (f.BRAND == b)]
        prev = ep[ep.a1 < t0]
        rows.append(dict(
            CodeClient=c, BRAND=b, channel=last.TYPE_CANAL,
            branch=str(ep.branch.iloc[-1]) if len(ep) else str(last.BRANCH_CODE),
            zone=str(ep.zone.iloc[-1]) if len(ep) else str(last.PRICELIST_CODE),
            pace26=pre.rev.mean() if len(pre) else np.nan, lvl26=last.lvl26, buy_freq26=last.buy_freq26,
            cust_pace26=cpre.groupby('t').rev.sum().reindex(range(t0 - 26, t0), fill_value=0).mean(),
            n_brands=cpre[cpre.rev > 0].BRAND.nunique(),
            wk_since_order=(t0 - ot.max()) if len(ot) else 999, wk_since_promo=(t0 - pt.max()) if len(pt) else 999,
            promo_share26=(pre.promo_rev.sum() / pre.rev.sum()) if pre.rev.sum() > 0 else np.nan,
            promos_52w=int(((ep.t0 < t0) & (ep.t0 >= t0 - 52)).sum()), past_n=len(prev),
            past_roi_own=(prev.net_own_only.sum() / prev.give.sum()) if len(prev) and prev.give.sum() > 0 else np.nan,
            rev_26w=pre.rev.sum(), rev_total=g.rev.sum()))
    S = pd.DataFrame(rows)
    S['as_of_week'] = str(p.week.max().date())
    S.to_parquet(f'{OUT}/pair_state.parquet', index=False)
    # promotion templates: each code as used on a brand x channel, from the scored episodes
    f['rate'] = f.give / (f.rev_during + f.discount + f.freegoods).where(lambda x: x > 0)
    T = f.groupby(['code', 'BRAND', 'channel']).agg(mechanic=('mechanic', 'first'), scope=('scope', 'first'),
                                                    depth=('rate', 'median'), threshold=('threshold', 'median'),
                                                    value_threshold=('value_threshold', 'max'), uses=('code', 'size'),
                                                    customers=('CodeClient', 'nunique'), last_used=('start', 'max'),
                                                    worth_it_rate=('y', 'mean')).reset_index()
    T.to_parquet(f'{OUT}/promo_templates.parquet', index=False)
    return S, T


def explore_numbers():
    """Headline figures of the Explore page that need the weekly panel (same definitions as the deck)."""
    pw = pd.read_parquet(f'{WORK}/panel_weekly.parquet')
    pw['yr'] = pw.week.dt.year
    nf = pw[(pw.promo == 0) & pw.yr.between(2015, 2017)]
    x = dict(promofree_week={int(k): float(v) for k, v in nf.groupby('yr').rev.mean().items()},
             promofree_order_prob={int(k): float(v) for k, v in nf.groupby('yr').rev.apply(lambda r: (r > 0).mean()).items()},
             definition='weeks with no promotion line for that customer x brand, from its first purchase, zero weeks included')
    with open(f'{OUT}/explore.json', 'w') as fh:
        json.dump(x, fh, indent=1)


def meta(L, C):
    files = sorted(x for x in os.listdir(DATA) if x.endswith('.csv'))
    h = hashlib.sha256()
    for x in files:
        with open(os.path.join(DATA, x), 'rb') as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    m = dict(built_at=time.strftime('%Y-%m-%d %H:%M'), data_folder=os.path.basename(os.path.normpath(DATA)),
             data_files=files, data_fingerprint=h.hexdigest()[:12],
             period_first=str(L.date.min().date()), period_last=str(L.date.max().date()),
             lines=int(len(L)), customers=int(L.CodeClient.nunique()), brands=int(L.BRAND.nunique()),
             revenue_total=float(L.rev.sum()), python=sys.version.split()[0])
    # data checks quoted on the Method page
    sr = pd.read_csv(os.path.join(DATA, 'sales_rows.csv'), usecols=['NUMERO_FACTURE'], dtype=str).NUMERO_FACTURE.str.strip()
    ih = pd.read_csv(os.path.join(DATA, 'invoice_head.csv'), usecols=['SINVOICE_CODE'], dtype=str).SINVOICE_CODE.str.strip()
    m['invoices_head'] = int(ih.nunique())
    m['invoices_missing_from_sales'] = int(len(set(ih) - set(sr)))
    log = open(os.path.join(WORK, 'prep_log.txt')).read()
    import re
    g = re.search(r'recovered code for (\d+) of (\d+) lines', log)
    if g:
        m['codes_recovered'], m['codes_missing'] = int(g.group(1)), int(g.group(2))
    with open(f'{OUT}/meta.json', 'w') as fh:
        json.dump(m, fh, indent=1)
    return m


def main():
    L, C = cube()
    customers()
    S, T = pair_state()
    explore_numbers()
    copied = []
    for src, names in COPY.items():
        for n in names:
            if os.path.exists(os.path.join(src, n)):
                shutil.copy2(os.path.join(src, n), os.path.join(OUT, os.path.basename(n)))
                copied.append(os.path.basename(n))
    m = meta(L, C)
    print(f'cube {len(C)} rows, pair_state {len(S)}, templates {len(T)}, copied {len(copied)} files')
    if 'plan.csv' not in copied:
        print('note: no plan.csv yet (pipeline/study/s6_plan.py); the platform shows the actions without the combined plan')
    print(json.dumps(m))


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')
    main()
