"""Baseline (counterfactual: revenue without promotion) + Test 2 (ML vs rules).

Usage: python3 src/baseline.py [OUT_DIR]
Trains only on CLEAN weeks: no promo line that week and not within 4 weeks after a promo week.
Time split: train on weeks before 2017-03-01, test on clean weeks from 2017-03-01 to 2018-02.
Compares LightGBM (and sklearn HistGradientBoosting) with rule baselines on the same test cells,
same metric (MAE in MAD per customer x brand x week), with bootstrap ranges over customer-brand pairs.
Then refits on all clean weeks and writes baseline predictions for every panel row.
"""
import sys, os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'out')
CUT = pd.Timestamp('2017-03-01')
CAT = ['CodeClient', 'BRAND', 'TYPE_CANAL', 'BRANCH_CODE', 'PRICELIST_CODE']
LAGS = ['lvl4', 'lvl8', 'lvl26', 'last_clean', 'buy_freq26', 'ly_same']
# no time index / pair age: trees cannot extrapolate a trend and it biased the test-year forecast (see REPORT)
NUM = ['ramadan', 'pre_ramadan', 'eid_fitr', 'eid_adha', 'pre_adha', 'holiday', 'summer', 'month', 'woy'] + LAGS
W = 8  # forecast horizon in weeks: 89% of promo episodes (+ after window) fit in 8 weeks
FEATS = CAT + NUM
RNG = np.random.default_rng(42)


def prep_X(df, cats=None):
    X = df[FEATS].copy()
    for c in CAT:
        X[c] = X[c].astype(str)
        X[c] = pd.Categorical(X[c], categories=cats[c] if cats else sorted(X[c].unique()))
    for c in NUM:
        X[c] = X[c].astype(float)
    return X


def fit_lgb(X, y, seed=0):
    m = lgb.LGBMRegressor(objective='poisson', n_estimators=500, learning_rate=0.03,
                          num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=seed, verbose=-1)
    m.fit(X, np.clip(y, 0, None))  # returns make a few weeks negative; tweedie needs >= 0
    return m


def fit_hgb(X, y):
    Xh = X.copy()
    for c in CAT:
        Xh[c] = Xh[c].cat.codes
    m = HistGradientBoostingRegressor(loss='poisson', max_iter=400, learning_rate=0.05,
                                      categorical_features=[Xh.columns.get_loc(c) for c in CAT], random_state=0)
    m.fit(Xh, np.clip(y, 0, None))
    return m, Xh


def boot_ci(err_by_pair, n=1000):
    """err_by_pair: DataFrame index pair, columns = model abs-error sums and counts."""
    pairs = err_by_pair.index.values
    res = {c: [] for c in err_by_pair.columns if c != 'n'}
    for _ in range(n):
        smp = err_by_pair.loc[RNG.choice(pairs, len(pairs))]
        for c in res:
            res[c].append(smp[c].sum() / smp['n'].sum())
    return {c: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for c, v in res.items()}, res


def main():
    panel = pd.read_parquet(f'{OUT}/panel_weekly.parquet')
    clean = panel[panel.clean & panel.lvl8.notna()].copy()
    tr = clean[clean.week < CUT]
    # Test year: features frozen at the start of each 8-week window, as when we predict a promo period
    te = panel[panel.week >= CUT].copy()
    te['win'] = (te.t - te.t.min()) // W
    te[LAGS] = te.sort_values('t').groupby(['CodeClient', 'BRAND', 'win'])[LAGS].transform('first')
    te = te[te.clean & te.lvl8.notna()]
    cats = {c: sorted(panel[c].astype(str).unique()) for c in CAT}
    Xtr, Xte = prep_X(tr, cats), prep_X(te, cats)
    m = fit_lgb(Xtr, tr.rev)
    hgb, _ = fit_hgb(Xtr, tr.rev)
    Xteh = Xte.copy()
    for c in CAT:
        Xteh[c] = Xteh[c].cat.codes
    pred = pd.DataFrame(index=te.index)
    pred['ML_LightGBM'] = m.predict(Xte)
    pred['ML_HistGB'] = hgb.predict(Xteh)
    pred['Hybrid_50pct_LGB_50pct_mean8'] = 0.5 * pred.ML_LightGBM + 0.5 * te.lvl8.fillna(0)
    pred['Rule_last_clean_week'] = te.last_clean.fillna(0)
    pred['Rule_mean_last8_clean'] = te.lvl8.fillna(0)
    pred['Rule_mean_last26_clean'] = te.lvl26.fillna(0)
    pred['Rule_same_period_last_year'] = te.ly_same.fillna(te.lvl8).fillna(0)
    pred['Rule_zero'] = 0.0
    g = [te.CodeClient, te.BRAND, te.win]
    ys = te.rev.groupby(g).sum()
    ps = pred.groupby(g).sum()
    ab = ps.sub(ys, axis=0).abs()  # error on the 8-week revenue sum of one customer x brand
    abw = pred.sub(te.rev, axis=0).abs()
    pairs = ab.index.droplevel(2)
    out = {'train_weeks_rows': int(len(tr)), 'test_week_rows': int(len(te)), 'test_windows': int(len(ab)),
           'test_pairs': int(pairs.nunique()), 'metric': 'MAE (MAD excl VAT) of the 8-week revenue sum per customer x brand',
           'models': {}}
    upairs = pairs.unique().values
    draws = {c: [] for c in pred.columns}
    abp = ab.groupby(level=[0, 1]).sum(); cnt = ab.groupby(level=[0, 1]).size()
    for _ in range(1000):
        smp = RNG.choice(np.arange(len(abp)), len(abp))
        for c in pred.columns:
            draws[c].append(abp[c].values[smp].sum() / cnt.values[smp].sum())
    for c in pred.columns:
        out['models'][c] = {'MAE_8week_sum': float(ab[c].mean()),
                            'MAE_8week_sum_95CI': [float(np.percentile(draws[c], 2.5)), float(np.percentile(draws[c], 97.5))],
                            'MAE_week': float(abw[c].mean()),
                            'bias_total_pct': float((pred[c].sum() - te.rev.sum()) / te.rev.sum() * 100)}
    for a, b in [('ML_LightGBM', 'Rule_mean_last8_clean'), ('ML_LightGBM', 'Rule_last_clean_week'),
                 ('Hybrid_50pct_LGB_50pct_mean8', 'Rule_mean_last8_clean')]:
        d = np.array(draws[a]) - np.array(draws[b])
        out[f'diff_{a}_minus_{b}_95CI'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    imp = pd.Series(m.booster_.feature_importance('gain'), index=FEATS).sort_values(ascending=False)
    out['lgb_feature_gain_top'] = {k: float(v) for k, v in (imp / imp.sum()).head(10).items()}
    with open(f'{OUT}/test2_model_vs_rules.json', 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))

    # refit on all clean weeks (3 seeds averaged) and predict every panel row
    Xall = prep_X(clean, cats)
    ms = [fit_lgb(Xall, clean.rev, seed=s) for s in range(3)]
    full = panel.copy()
    Xf = prep_X(full, cats)
    full['base_lgb'] = np.mean([mm.predict(Xf) for mm in ms], axis=0)
    full['base_ml'] = 0.5 * full.base_lgb + 0.5 * full.lvl8.fillna(0)  # hybrid = main baseline
    full['base_mean8'] = full.lvl8
    full['base_ly'] = full.ly_same.fillna(full.lvl8)
    typ = panel[panel.clean].groupby(['CodeClient', 'BRAND']).rev.mean().rename('base_typical')
    full = full.merge(typ, left_on=['CodeClient', 'BRAND'], right_index=True, how='left')
    # seasonal-matched: mean of the pair's clean weeks in the same calendar month (all years)
    seas = panel[panel.clean].groupby(['CodeClient', 'BRAND', 'month']).rev.mean().rename('base_season')
    full = full.merge(seas, left_on=['CodeClient', 'BRAND', 'month'], right_index=True, how='left')
    full['base_season'] = full.base_season.fillna(full.base_typical)
    assert len(full) == len(panel)
    full.to_parquet(f'{OUT}/panel_with_baseline.parquet', index=False)
    print('saved panel_with_baseline', len(full))


if __name__ == '__main__':
    main()
