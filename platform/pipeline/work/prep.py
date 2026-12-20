"""Prep: clean sales_rows and build a weekly customer x brand panel.

Usage: python3 src/prep.py [DATA_DIR] [OUT_DIR]
Applies the team's cleaning fixes (see teammate DATA_CLEANING notes):
 - strip / normalise text (incl. non-breaking spaces), drop empty columns
 - sales_rows is the main table; branch + price list joined from invoice_head (row count checked)
 - lines with a discount but no promo code are promotional; code recovered from promo_details
 - revenue excl. VAT = CA_NET / 1.2, same for REMISE
 - March 2018 dropped (partial), returns kept as recorded, CUST000059 flagged
Free goods valuation: on free-goods lines CA_NET = paid units x normal price and
REMISE = free units x normal unit price (checked: REMISE / (free units x non-promo
median price of the same article) = 1.00 at the median). So free-goods value = REMISE/1.2.
On %-discount lines CA_NET is already net of REMISE.
"""
import sys, os
import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'data')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'out')
os.makedirs(OUT, exist_ok=True)
VAT = 1.2
BRAND_TOKENS = {'SLV': ['SLV', 'SEL'], 'MNT': ['MNT'], 'BRZ': ['BRZ', 'BRYZA'], 'VVR': ['VVR', 'VIVA'],
                'PRL': ['PRL'], 'FZO': ['FZO', 'FIZZO'], 'ZST': ['ZST']}


def log(msg):
    print(msg)
    with open(os.path.join(OUT, 'prep_log.txt'), 'a') as f:
        f.write(msg + '\n')


def clean_text(df):
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith('str'):
            df[c] = (df[c].astype('string').str.replace('\xa0', ' ', regex=False)
                     .str.replace(r'\s+', ' ', regex=True).str.strip())
            df[c] = df[c].replace({'NULL': pd.NA, '': pd.NA})
    return df


def main():
    open(os.path.join(OUT, 'prep_log.txt'), 'w').close()
    s = clean_text(pd.read_csv(f'{DATA}/sales_rows.csv', low_memory=False))
    h = clean_text(pd.read_csv(f'{DATA}/invoice_head.csv', low_memory=False))
    p = clean_text(pd.read_csv(f'{DATA}/promo_details.csv', low_memory=False))
    cal = clean_text(pd.read_csv(f'{DATA}/calendar_events.csv'))
    log(f'sales_rows raw rows: {len(s)}')

    s['date'] = pd.to_datetime(dict(year=s.ANNEE, month=s.MOIS, day=s.JOUR))
    s = s[s.date < '2018-03-01'].copy()
    log(f'after dropping March 2018: {len(s)}')

    # branch, price list zone from invoice_head (1 invoice : n rows)
    hh = h[['SINVOICE_CODE', 'BRANCH_CODE', 'PRICELIST_CODE']].drop_duplicates('SINVOICE_CODE')
    n0 = len(s)
    s = s.merge(hh, left_on='NUMERO_FACTURE', right_on='SINVOICE_CODE', how='left')
    assert len(s) == n0, 'join with invoice_head changed row count'
    log(f'after join invoice_head: {len(s)} rows, missing branch: {s.BRANCH_CODE.isna().sum()}')

    # promo flag and code recovery
    s['REMISE'] = s.REMISE.fillna(0)
    s['code'] = s.PROMO_CODE_ARTICLE.fillna(s.PROMO_CODE_MIX_ARTICLE)
    s['scope'] = np.where(s.PROMO_CODE_ARTICLE.notna(), 'ARTICLE',
                          np.where(s.PROMO_CODE_MIX_ARTICLE.notna(), 'BASKET', pd.NA))
    need = s.code.isna() & ((s.REMISE > 0) | (s.QTE_GRATUIT > 0))
    log(f'lines with discount/free goods but no code: {need.sum()}')
    pc = p[['SINVOICE_CODE', 'PROMO_CODE']].drop_duplicates()
    cand = s.loc[need, ['NUMERO_FACTURE', 'BRAND']].reset_index().merge(
        pc, left_on='NUMERO_FACTURE', right_on='SINVOICE_CODE', how='left')

    def score(r):
        if pd.isna(r.PROMO_CODE):
            return -1
        return int(any(t in r.PROMO_CODE.upper() for t in BRAND_TOKENS.get(r.BRAND, [r.BRAND])))
    cand['sc'] = cand.apply(score, axis=1)
    best = cand.sort_values(['index', 'sc'], ascending=[True, False]).drop_duplicates('index').set_index('index')
    s.loc[best.index, 'code'] = best.PROMO_CODE.values
    s.loc[best.index, 'scope'] = 'BASKET_RECOVERED'
    log(f'recovered code for {best.PROMO_CODE.notna().sum()} of {need.sum()} lines '
        f'({(best.sc == 1).sum()} with a brand match in the code)')
    s['code'] = s.code.fillna(pd.NA)
    s['is_promo'] = s.code.notna() | (s.REMISE > 0) | (s.QTE_GRATUIT > 0)
    s['code'] = s.code.where(~(s.is_promo & s.code.isna()), 'UNKNOWN')
    s['mechanic'] = np.where(~s.is_promo, 'NONE', np.where(s.QTE_GRATUIT > 0, 'FREE_GOODS', 'DISCOUNT'))

    # money excl VAT
    s['rev'] = s.CA_NET / VAT
    s['remise_x'] = s.REMISE / VAT
    s['fg_value'] = np.where(s.QTE_GRATUIT > 0, s.remise_x, 0.0)
    s['disc_value'] = np.where(s.QTE_GRATUIT > 0, 0.0, s.remise_x)
    s['promo_rev'] = np.where(s.is_promo, s.rev, 0.0)
    s['big_cust'] = s.CodeClient == 'CUST000059'

    # weekly index (Monday weeks)
    s['week'] = s.date.dt.to_period('W-SUN').dt.start_time
    keep = ['NUMERO_FACTURE', 'date', 'week', 'TYPE_CANAL', 'CodeClient', 'BRANCH_CODE', 'PRICELIST_CODE',
            'CODE_PRODUIT', 'PRODUIT', 'BRAND', 'ACTIVITE', 'FORMAT', 'QTE_PACK', 'QTE_GRATUIT', 'rev',
            'remise_x', 'fg_value', 'disc_value', 'promo_rev', 'is_promo', 'code', 'scope', 'mechanic', 'big_cust']
    lines = s[keep].copy()
    lines.to_parquet(f'{OUT}/lines_clean.parquet', index=False)
    log(f'lines_clean: {len(lines)} rows; revenue excl VAT {lines.rev.sum():,.0f}; '
        f'promo cost (discount+free goods) {lines.remise_x.sum():,.0f}')

    # customer attributes (most frequent)
    cattr = (lines.groupby('CodeClient')[['TYPE_CANAL', 'BRANCH_CODE', 'PRICELIST_CODE']]
             .agg(lambda x: x.mode().iloc[0] if x.notna().any() else pd.NA))

    # weekly cells
    def dom_code(g):
        g = g[g.is_promo]
        if g.empty:
            return pd.NA
        return g.groupby('code').rev.sum().idxmax()
    agg = lines.groupby(['CodeClient', 'BRAND', 'week']).agg(
        rev=('rev', 'sum'), packs=('QTE_PACK', 'sum'), free_units=('QTE_GRATUIT', 'sum'),
        disc_value=('disc_value', 'sum'), fg_value=('fg_value', 'sum'), promo_rev=('promo_rev', 'sum'),
        n_lines=('rev', 'size'), promo_lines=('is_promo', 'sum'))
    codes = lines[lines.is_promo].groupby(['CodeClient', 'BRAND', 'week']).apply(
        lambda g: g.groupby('code').rev.sum().idxmax(), include_groups=False).rename('code')
    mech = lines[lines.is_promo].groupby(['CodeClient', 'BRAND', 'week']).apply(
        lambda g: g.groupby('mechanic').rev.sum().idxmax(), include_groups=False).rename('mechanic')
    scope = lines[lines.is_promo].groupby(['CodeClient', 'BRAND', 'week']).apply(
        lambda g: g.groupby('scope').rev.sum().idxmax() if g.scope.notna().any() else 'UNKNOWN',
        include_groups=False).rename('scope')
    agg = agg.join(codes).join(mech).join(scope).reset_index()
    log(f'weekly non-empty cells: {len(agg)}')

    # full grid: each customer x brand from its first purchase week to last week of data
    weeks = pd.date_range(lines.week.min(), lines.week.max(), freq='7D')
    first = agg.groupby(['CodeClient', 'BRAND']).week.min()
    grid = []
    for (c, b), w0 in first.items():
        ws = weeks[weeks >= w0]
        grid.append(pd.DataFrame({'CodeClient': c, 'BRAND': b, 'week': ws}))
    grid = pd.concat(grid, ignore_index=True)
    panel = grid.merge(agg, on=['CodeClient', 'BRAND', 'week'], how='left')
    assert len(panel) == len(grid)
    num = ['rev', 'packs', 'free_units', 'disc_value', 'fg_value', 'promo_rev', 'n_lines', 'promo_lines']
    panel[num] = panel[num].fillna(0)
    panel['promo'] = panel.promo_lines > 0
    panel['promo_share'] = np.where(panel.rev > 0, panel.promo_rev / panel.rev.where(panel.rev > 0), 0).clip(0, 1)
    panel = panel.merge(cattr, left_on='CodeClient', right_index=True, how='left')
    assert len(panel) == len(grid)
    log(f'panel rows (incl. zero weeks): {len(panel)}; customer-brand pairs: {len(first)}; '
        f'revenue check {panel.rev.sum():,.0f}')

    # calendar features
    cal['date'] = pd.to_datetime(cal.date)
    rs = cal[cal.event == 'Ramadan start'].date.values
    re_ = cal[cal.event == 'Ramadan end'].date.values
    adha = cal[cal.event == 'Eid al-Adha'].date.drop_duplicates().values
    fitr = cal[cal.event == 'Eid al-Fitr'].date.values
    hol = cal.date.values
    wk = pd.Series(weeks)
    we = wk + pd.Timedelta(days=6)
    def overlaps(starts, ends):
        out = np.zeros(len(wk), bool)
        for a, b in zip(starts, ends):
            out |= (wk.values <= b) & (we.values >= a)
        return out
    calf = pd.DataFrame({'week': weeks})
    calf['ramadan'] = overlaps(rs, re_)
    calf['pre_ramadan'] = overlaps(rs - np.timedelta64(14, 'D'), rs - np.timedelta64(1, 'D'))
    calf['eid_fitr'] = overlaps(fitr, fitr)
    calf['eid_adha'] = overlaps(adha, adha)
    calf['pre_adha'] = overlaps(adha - np.timedelta64(14, 'D'), adha - np.timedelta64(1, 'D'))
    calf['holiday'] = overlaps(hol, hol)
    calf['summer'] = calf.week.dt.month.isin([6, 7, 8])
    calf['month'] = calf.week.dt.month
    calf['woy'] = calf.week.dt.isocalendar().week.astype(int).values
    calf['t'] = np.arange(len(calf))
    panel = panel.merge(calf, on='week', how='left')
    assert len(panel) == len(grid)

    # weeks since last promo, clean flag, lagged clean level (past only)
    panel = panel.sort_values(['CodeClient', 'BRAND', 'week']).reset_index(drop=True)
    g = panel.groupby(['CodeClient', 'BRAND'], sort=False)
    last_promo_t = panel.t.where(panel.promo)
    last_promo_t = last_promo_t.groupby([panel.CodeClient, panel.BRAND]).ffill()
    panel['weeks_since_promo'] = (panel.t - last_promo_t).fillna(999)
    panel['clean'] = (~panel.promo) & (panel.weeks_since_promo > 4)
    cr = panel.rev.where(panel.clean)
    def past_mean(x, n):
        return x.shift(1).rolling(n, min_periods=1).mean()
    # mean over the last N CLEAN weeks (promo weeks skipped, so a promo never leaks into the level)
    for n in (4, 8, 26):
        vals = []
        for _, idx in g.groups.items():
            sub = cr.loc[idx].dropna()
            incl = sub.rolling(n, min_periods=1).mean()  # includes current clean week
            excl = sub.shift(1).rolling(n, min_periods=1).mean()
            s_all = pd.Series(np.nan, index=idx)
            s_all.loc[sub.index] = excl.values
            carry = pd.Series(np.nan, index=idx)
            carry.loc[sub.index] = incl.values
            carry = carry.shift(1).ffill()
            s_all = s_all.fillna(carry)
            vals.append(s_all)
        panel[f'lvl{n}'] = pd.concat(vals).reindex(panel.index)
    # last clean week value and buy frequency over last 26 clean weeks
    vals, freq = [], []
    for _, idx in g.groups.items():
        sub = cr.loc[idx].dropna()
        a = pd.Series(np.nan, index=idx); a.loc[sub.index] = sub.values
        vals.append(a.shift(1).ffill())
        b = pd.Series(np.nan, index=idx); b.loc[sub.index] = (sub > 0).astype(float).rolling(26, min_periods=1).mean().values
        freq.append(b.shift(1).ffill())
    panel['last_clean'] = pd.concat(vals).reindex(panel.index)
    panel['buy_freq26'] = pd.concat(freq).reindex(panel.index)
    # same period last year: mean of clean weeks 50-54 weeks earlier
    key = panel.set_index(['CodeClient', 'BRAND', 't']).rev.where(panel.set_index(['CodeClient', 'BRAND', 't']).clean.values)
    ly = []
    for d in range(50, 55):
        k = pd.MultiIndex.from_arrays([panel.CodeClient, panel.BRAND, panel.t - d])
        ly.append(key.reindex(k).values)
    panel['ly_same'] = np.nanmean(np.vstack(ly), axis=0)
    panel['pair_age'] = g.cumcount()
    panel.to_parquet(f'{OUT}/panel_weekly.parquet', index=False)
    log(f'panel saved: {len(panel)} rows, {panel.promo.sum()} promo weeks, {panel.clean.sum()} clean weeks')


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    main()
