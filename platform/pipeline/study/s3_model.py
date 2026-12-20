"""Step 3: a model that predicts, BEFORE a promotion runs, whether it will be worth it.

Unit: promotion episode (study/out/episode_scores.parquet).
Target: "worth it" = own-brand net incremental revenue >= money given (own-brand ROI >= 1).
  Own-brand ROI is used because cannibalisation is not measurable episode by episode (its 95% range spans zero
  for almost every segment, step 2); it is applied afterwards at promotion level.
Features (all known at the start of the episode, nothing from the episode itself):
  offer design: brand, business line, mechanic, scope (article / basket), discount depth of the code
               (median over its earlier uses), trigger threshold (promo_details MINIMUMVALUE), value threshold flag
  who: channel, branch, price-list zone, customer's usual weekly revenue on the brand (26 weeks, all weeks),
       promo-free level and buying frequency (clean weeks), customer's total weekly revenue, number of brands bought,
       weeks since last order and last promo, promos of this pair in the last 52 weeks, pair's past own-brand ROI
       (earlier episodes only), customer's share of brand revenue bought on promo in the last 26 weeks
  when: month, Ramadan / pre-Ramadan / pre-Eid al-Adha / summer flags of the start week
Validation: time split. Train on episodes starting before 2017-03-01, test on the last 12 months
(2017-03-01 to 2018-02). Same cases, same metric for every method. 95% ranges by bootstrap over customers.
Compared with rules: base rate; segment rule (brand x channel x mechanic worth-it rate in training years);
pair rule (this customer x brand's past worth-it rate, else segment).
Decision metric: if a manager keeps only the half of test promotions the method ranks highest, how much own-brand
net revenue per MAD given do the kept ones bring vs the dropped ones?
"""
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
from common import WORK_OUT, OUT, DATA

warnings.filterwarnings('ignore')
CUT = pd.Timestamp('2017-03-01')
RNG = np.random.default_rng(5)
CAT = ['BRAND', 'ACTIVITE', 'channel', 'mechanic', 'scope', 'zone', 'branch']
NUM = ['depth', 'threshold', 'value_threshold', 'pace26', 'lvl26', 'buy_freq26', 'cust_pace26', 'n_brands',
       'wk_since_order', 'wk_since_promo', 'promos_52w', 'past_roi_own', 'past_n', 'promo_share26',
       'month', 'ramadan', 'pre_ramadan', 'pre_adha', 'summer']
ACT = {'BRZ': 'EAU', 'MNT': 'EAU', 'PRL': 'EAU', 'SLV': 'EAU', 'VVR': 'EAU', 'FZO': 'SOD', 'ZST': 'SOD'}


def code_terms():
    p = pd.read_csv(f'{DATA}/promo_details.csv', low_memory=False)
    for c in p.columns:
        if p[c].dtype == object:
            p[c] = p[c].astype(str).str.replace('\xa0', ' ').str.strip()
    t = p.groupby('PROMO_CODE').agg(threshold=('MINIMUMVALUE', 'median'), bp_type=('BREAKPOINTTYPE', 'median'))
    t['value_threshold'] = ((t.bp_type == 2) | (t.threshold >= 400)).astype(float)
    return t[['threshold', 'value_threshold']]


def features(e, p):
    e = e.sort_values('start').reset_index(drop=True)
    e['ACTIVITE'] = e.BRAND.map(ACT)
    # depth of the code from its EARLIER episodes only (first use: the brand x mechanic median so far, else NaN)
    e['rate'] = e.give / (e.rev_during + e.discount + e.freegoods).where(lambda x: x > 0)
    e['depth'] = e.groupby('code').rate.transform(lambda x: x.expanding().median().shift(1))
    e['depth'] = e.depth.fillna(e.groupby(['BRAND', 'mechanic']).rate.transform(lambda x: x.expanding().median().shift(1)))
    e = e.merge(code_terms(), left_on='code', right_index=True, how='left')
    # pair history at t0 from the weekly panel
    key = p.set_index(['CodeClient', 'BRAND', 't'])
    rows = []
    cust = {c: g for c, g in p.groupby('CodeClient')}
    pair = {k: g.set_index('t').sort_index() for k, g in p.groupby(['CodeClient', 'BRAND'])}
    for r in e.itertuples():
        g = pair[(r.CodeClient, r.BRAND)]
        t0 = int(r.t0)
        pre = g.loc[t0 - 26:t0 - 1]
        last = g.loc[t0] if t0 in g.index else None
        orders = g.loc[:t0 - 1]
        ot = orders.index[orders.rev > 0]
        pt = orders.index[orders.promo]
        cg = cust[r.CodeClient]
        cpre = cg[(cg.t >= t0 - 26) & (cg.t < t0)]
        rows.append(dict(
            pace26=pre.rev.mean() if len(pre) else np.nan,
            lvl26=last.lvl26 if last is not None else np.nan,
            buy_freq26=last.buy_freq26 if last is not None else np.nan,
            cust_pace26=cpre.groupby('t').rev.sum().reindex(range(t0 - 26, t0), fill_value=0).mean(),
            n_brands=cpre[cpre.rev > 0].BRAND.nunique(),
            wk_since_order=(t0 - ot.max()) if len(ot) else 999,
            wk_since_promo=(t0 - pt.max()) if len(pt) else 999,
            promo_share26=(pre.promo_rev.sum() / pre.rev.sum()) if pre.rev.sum() > 0 else np.nan))
    e = pd.concat([e, pd.DataFrame(rows, index=e.index)], axis=1)
    # promos of the pair in the last 52 weeks and its past own-brand ROI (episodes that ENDED before t0)
    e['promos_52w'] = 0
    e['past_roi_own'] = np.nan
    e['past_n'] = 0
    for (c, b), g in e.groupby(['CodeClient', 'BRAND']):
        for i in g.index:
            t0 = e.at[i, 't0']
            prev = g[g.a1 < t0]
            e.at[i, 'promos_52w'] = int(((g.t0 < t0) & (g.t0 >= t0 - 52)).sum())
            e.at[i, 'past_n'] = len(prev)
            if len(prev) and prev.give.sum() > 0:
                e.at[i, 'past_roi_own'] = prev.net_own_only.sum() / prev.give.sum()
    cal = p.drop_duplicates('t').set_index('t')[['ramadan', 'pre_ramadan', 'pre_adha', 'summer', 'month']]
    e = e.join(cal, on='t0')
    for c in ['ramadan', 'pre_ramadan', 'pre_adha', 'summer']:
        e[c] = e[c].astype(float)
    return e


def prep(X, cats):
    X = X[CAT + NUM].copy()
    for c in CAT:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in NUM:
        X[c] = X[c].astype(float)
    return X


def boot(test, cols, n=1000):
    """Bootstrap over customers: AUC per method and AUC difference model - best rule."""
    custs = test.CodeClient.unique()
    groups = {c: np.where(test.CodeClient.values == c)[0] for c in custs}
    out = {c: [] for c in cols}
    for _ in range(n):
        idx = np.concatenate([groups[c] for c in RNG.choice(custs, len(custs))])
        y = test.y.values[idx]
        if y.min() == y.max():
            continue
        for c in cols:
            out[c].append(roc_auc_score(y, test[c].values[idx]))
    return {c: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for c, v in out.items()}, out


def keep_half_value(test, col):
    """Keep the half of promotions ranked highest by `col`: own-brand net per MAD given, kept vs dropped."""
    t = test.sort_values(col, ascending=False)
    k = t.iloc[:len(t) // 2]
    d = t.iloc[len(t) // 2:]
    return dict(kept_roi=float(k.net_own_only.sum() / k.give.sum()), dropped_roi=float(d.net_own_only.sum() / d.give.sum()),
                kept_net=float(k.net_own_only.sum()), dropped_net=float(d.net_own_only.sum()),
                kept_give=float(k.give.sum()), dropped_give=float(d.give.sum()))


def main():
    p = pd.read_parquet(f'{WORK_OUT}/panel_with_baseline.parquet')
    for c in ['CodeClient', 'BRAND', 'code', 'mechanic', 'TYPE_CANAL']:
        p[c] = p[c].astype(object)
    e = pd.read_parquet(f'{OUT}/episode_scores.parquet')
    for c in ['CodeClient', 'BRAND', 'channel', 'mechanic', 'code', 'scope', 'zone']:
        e[c] = e[c].astype(object)
    e['roi_own'] = e.net_own_only / e.give
    e['y'] = (e.roi_own >= 1).astype(int)
    e = features(e, p)
    e.to_parquet(f'{OUT}/model_features.parquet', index=False)
    tr, te = e[e.start < CUT].copy(), e[e.start >= CUT].copy()
    cats = {c: sorted(e[c].astype(str).unique()) for c in CAT}
    print('train', len(tr), 'test', len(te), 'worth-it rate train', round(tr.y.mean(), 3), 'test', round(te.y.mean(), 3))
    params = dict(objective='binary', n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    preds = []
    for seed in range(5):
        m = lgb.LGBMClassifier(random_state=seed, **params).fit(prep(tr, cats), tr.y)
        preds.append(m.predict_proba(prep(te, cats))[:, 1])
    te['p_model'] = np.mean(preds, axis=0)
    # rules (fitted on training years only)
    te['p_base'] = tr.y.mean()
    seg = tr.groupby(['BRAND', 'channel', 'mechanic']).y.agg(['mean', 'size'])
    te = te.merge(seg.rename(columns={'mean': 'seg_rate', 'size': 'seg_n'}), left_on=['BRAND', 'channel', 'mechanic'],
                  right_index=True, how='left')
    te['p_segment'] = te.seg_rate.where(te.seg_n >= 10).fillna(tr.y.mean())
    pr = tr.groupby(['CodeClient', 'BRAND']).y.agg(['mean', 'size'])
    te = te.merge(pr.rename(columns={'mean': 'pair_rate', 'size': 'pair_n'}), left_on=['CodeClient', 'BRAND'],
                  right_index=True, how='left')
    te['p_pair'] = np.where(te.pair_n.fillna(0) >= 3, te.pair_rate, te.p_segment)
    cols = ['p_model', 'p_segment', 'p_pair']
    res = {'n_train': len(tr), 'n_test': len(te), 'worth_it_rate_train': float(tr.y.mean()),
           'worth_it_rate_test': float(te.y.mean())}
    for c in cols + ['p_base']:
        res[c] = dict(auc=float(roc_auc_score(te.y, te[c])) if c != 'p_base' else 0.5,
                      brier=float(brier_score_loss(te.y, te[c])), keep_half=keep_half_value(te, c) if c != 'p_base' else None)
    ci, draws = boot(te, cols)
    for c in cols:
        res[c]['auc_95'] = ci[c]
    best_rule = max(['p_segment', 'p_pair'], key=lambda c: res[c]['auc'])
    diff = np.array(draws['p_model']) - np.array(draws[best_rule])
    res['auc_gain_vs_best_rule'] = dict(rule=best_rule, gain=float(res['p_model']['auc'] - res[best_rule]['auc']),
                                        gain_95=(float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))))
    # feature importance: SHAP on a model refit on all episodes (the one the platform uses to score new promotions)
    import shap
    full = lgb.LGBMClassifier(random_state=0, **params).fit(prep(e, cats), e.y)
    sv = shap.TreeExplainer(full).shap_values(prep(e, cats))
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(0), index=CAT + NUM).sort_values(ascending=False)
    res['shap_mean_abs'] = {k: float(v) for k, v in imp.items()}
    full.booster_.save_model(f'{OUT}/promo_worth_model.txt')
    with open(f'{OUT}/promo_worth_model_categories.json', 'w') as f:
        json.dump(cats, f)
    e['p_worth_insample'] = full.predict_proba(prep(e, cats))[:, 1]
    te[['CodeClient', 'BRAND', 'channel', 'mechanic', 'code', 'start', 'give', 'net_own_only', 'roi_own', 'y'] + cols]\
        .to_parquet(f'{OUT}/model_test_predictions.parquet', index=False)
    with open(f'{OUT}/model_results.json', 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'shap_mean_abs'}, indent=1))
    print('SHAP top 10'); print(imp.head(10).round(4).to_string())


if __name__ == '__main__':
    main()
