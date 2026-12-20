"""Shared pieces of the ArteDrink platform: where results live, how they load, formatting, KPI maths, look.

The platform reads only the precomputed tables in the platform folder (outputs/platform by default, or the
folder in the DQ_PLATFORM environment variable), written by `python run_pipeline.py --data <case folder>`.
No raw data is read here and every number on screen comes from those tables.
"""
import base64
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PLATFORM = os.environ.get('DQ_PLATFORM', os.path.join(REPO, 'outputs', 'platform'))

# The what-if and the model scorer reuse the pipeline's own code, pointed at the platform folder.
os.environ['DQ_STUDY_OUT'] = PLATFORM
os.environ.setdefault('DQ_CHARTS', os.path.join(PLATFORM, 'charts'))
sys.path.insert(0, os.path.join(REPO, 'pipeline', 'study'))

# ---------------------------------------------------------------- palette (blue scale only, shared with the deck: final/v3/STYLE-v3.md)
NAVY = '#0B1F3A'        # titles, key numbers, dark fills
DEEP = '#1D4ED8'        # primary accent
BLUE = '#3B82F6'
TEAL = '#0EA5A4'        # second accent, positive values
SKY = '#7DD3FC'
MIST = '#E0F2FE'        # light fills, highlights
SLATE = '#64748B'       # negative values (no red, no green)
ACCENT, ACCENT_BG, ACCENT_DIM = DEEP, MIST, SKY
POS, POS_BG = TEAL, '#E6F7F7'
NEG, NEG_BG = SLATE, '#F1F5F9'
AMBER, AMBER_BG = BLUE, '#EFF6FF'   # "uncertain / test first" tone, kept in the blue scale
INK = '#111827'
GREY = '#6B7280'
MUTED = '#9CA3AF'
LIGHT = '#D1D5DB'
BORDER = '#E5E7EB'
BG = '#FFFFFF'
SUBTLE = '#F8FAFC'
SERIES = [NAVY, DEEP, BLUE, TEAL, SKY]

BRAND_NAMES = {'SLV': 'SLV water', 'MNT': 'MNT water', 'BRZ': 'BRZ water', 'PRL': 'PRL water', 'VVR': 'VVR water',
               'FZO': 'FZO soda', 'ZST': 'ZST soda'}
CHANNEL = {'DIRECT': 'Direct', 'INDIRECT': 'Wholesalers'}
CHANNEL_SHORT = CHANNEL
MECH = {'NONE': 'No promotion', 'DISCOUNT': '% discount', 'FREE_GOODS': 'Free goods (N+1)'}


def yl(y):
    """Years are relabelled in the case data: show them as Y1, Y2, ... like the deck."""
    return f'Y{int(y) - 2014}'


# key in the episode table -> (label, explanation, column in the weekly table)
REFERENCES = {
    'main': ('ML baseline (promo-free weeks)', 'What the customer buys of this brand in a week with no promotion, predicted by LightGBM blended with its last 8 promo-free weeks (season, Ramadan, Eid included).', 'main'),
    'lgb_only': ('ML model alone', 'LightGBM prediction only.', 'lgb_only'),
    'mean8': ('Last 8 promo-free weeks', 'Average of the customer\'s last 8 weeks without a promotion.', 'mean8'),
    'typical_week': ('Typical week', 'The customer\'s average promo-free week, no season.', 'typical_week'),
    'same_month': ('Same month, no promo', 'The customer\'s average promo-free week in the same month.', 'same_month'),
    'runrate26': ('Usual pace, last 6 months', 'The customer\'s average week over the 26 weeks before, promotion or not.', 'runrate26'),
    'runrate_ly': ('Usual pace, last year', 'The customer\'s average week over the same weeks a year earlier.', 'runrate_ly'),
    'placebo_adj': ('Usual pace (strict)', 'The customer\'s usual pace over the 26 weeks before, minus what an ordinary order without promotion already adds.', 'runrate26'),
}
PROMO_FREE = ['main', 'lgb_only', 'mean8', 'typical_week', 'same_month']
STRICT = 'placebo_adj'


# ---------------------------------------------------------------- formatting
def mad(x, signed=False, unit=True):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return 'n/a'
    s = '+' if signed and x > 0 else ('−' if x < 0 else '')
    a = abs(float(x))
    u = ' MAD' if unit else ''
    if a >= 1e6:
        return f'{s}{a / 1e6:.2f}M{u}'
    if a >= 1e3:
        return f'{s}{a / 1e3:.1f}k{u}'
    return f'{s}{a:.0f}{u}'


def pct(x, d=0, signed=False):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return 'n/a'
    if abs(x) * 100 < 0.5 * 10 ** -d:
        x = 0.0
    s = '+' if signed and x > 0 else ('−' if x < 0 else '')
    return f'{s}{abs(x) * 100:.{d}f}%'


def num(x, d=1, signed=False):
    """Plain number with a real minus sign."""
    s = '+' if signed and x > 0 else ('−' if x < 0 else '')
    return f'{s}{abs(x):.{d}f}'


def rng(t):
    """Parse a range stored as '(a, b)' or '[a b]' text into two floats."""
    if isinstance(t, (tuple, list, np.ndarray)):
        return float(t[0]), float(t[1])
    v = str(t).replace('(', ' ').replace(')', ' ').replace('[', ' ').replace(']', ' ').replace(',', ' ').split()
    v = [float(x) for x in v if x.lower() != 'nan']
    return (v[0], v[1]) if len(v) == 2 else (np.nan, np.nan)


# ---------------------------------------------------------------- data
def ready():
    return os.path.exists(os.path.join(PLATFORM, 'meta.json'))


def _p(name):
    return os.path.join(PLATFORM, name)


@st.cache_data(show_spinner=False)
def load():
    d = {}
    for n in ['cube', 'customers', 'episodes_app', 'episode_weeks', 'pair_year', 'pair_state', 'promo_templates',
              'model_test_predictions']:
        d[n] = pd.read_parquet(_p(f'{n}.parquet'))
    for n in ['elasticity', 'brand_profiles', 'score_brand', 'score_brand_channel', 'score_code_channel', 'score_channel_mech',
              'reco_depth_cuts', 'reco_end_extend', 'reco_targeting', 'reco_targeting_by_code', 'never_bought', 'candidates_test1']:
        d[n] = pd.read_csv(_p(f'{n}.csv'))
    for n in ['overview', 'test2_model_vs_rules', 'model_results', 'meta', 'explore']:
        with open(_p(f'{n}.json')) as f:
            d[n] = json.load(f)
    d['plan'] = pd.read_csv(_p('plan.csv')) if os.path.exists(_p('plan.csv')) else None
    d['plan_meta'] = json.load(open(_p('plan.json'))) if os.path.exists(_p('plan.json')) else None
    E = d['episodes_app']
    for c in ('during', 'after', 'other', 'base_during'):
        E[f'{c}_placebo_adj'] = E[f'{c}_runrate26']
    E['anchor_placebo_adj'] = -(E.plc_rate * E.win_weeks)
    for k in ('episodes_app', 'pair_year', 'cube', 'customers', 'pair_state', 'promo_templates'):
        for c in d[k].columns:
            if d[k][c].dtype.name in ('string', 'str') or str(d[k][c].dtype).startswith('string'):
                d[k][c] = d[k][c].astype(object)
    return d


@st.cache_resource(show_spinner=False)
def model():
    import lightgbm as lgb
    m = lgb.Booster(model_file=_p('promo_worth_model.txt'))
    cats = json.load(open(_p('promo_worth_model_categories.json')))
    return m, cats


# ---------------------------------------------------------------- KPI maths (Prove page)
def boot_sum(v, n=1000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float(v.sum()), float(v.sum())
    r = np.random.default_rng(seed)
    s = v[r.integers(0, len(v), (n, len(v)))].sum(axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def kpis(E, ref):
    h = E.dropna(subset=[f'net_{ref}'])
    k = dict(n=len(E), n_ref=len(h), customers=E.CodeClient.nunique(), promo_rev=float(h.rev_during.sum()),
             net=float(h[f'net_{ref}'].sum()), during=float(h[f'during_{ref}'].sum()), after=float(h[f'after_{ref}'].sum()),
             other=float(h[f'other_{ref}'].sum()), free_goods=float(h.freegoods.sum()), discount=float(h.discount.sum()),
             anchor=float(h[f'anchor_{ref}'].sum()) if f'anchor_{ref}' in h else 0.0)
    k['subsidy'] = float(min(1, max(0, h[f'base_during_{ref}'].sum() / max(h.rev_during.sum(), 1e-9))))
    k['net_ci'] = boot_sum(h[f'net_{ref}'].values)
    l12 = h[h.last12]
    k['net_12m'] = float(l12[f'net_{ref}'].sum())
    k['net_12m_ci'] = boot_sum(l12[f'net_{ref}'].values, seed=1)
    k['given_12m'] = float(l12.discount.sum() + l12.freegoods.sum())
    return k


def all_refs(E):
    rows = []
    for k, (lab, _, _) in REFERENCES.items():
        h = E.dropna(subset=[f'net_{k}'])
        lo, hi = boot_sum(h[f'net_{k}'].values)
        rows.append(dict(key=k, reference=lab, net=float(h[f'net_{k}'].sum()), lo=lo, hi=hi,
                         other=float(h[f'other_{k}'].sum()), after=float(h[f'after_{k}'].sum()),
                         net_12m=float(h[h.last12][f'net_{k}'].sum()), episodes=len(h)))
    return pd.DataFrame(rows)


def recommend(E, ref):
    """Same plain rule for every selection, built on two bounds:
    generous = ML baseline (promo-free weeks: every promotion order counts as extra);
    strict   = usual pace minus what an ordinary order adds (only what beats normal buying counts).
      fewer than 15 promotions                                  -> not enough evidence
      strict comparison positive with its 95% range above zero  -> EXTEND (pays even on the strictest view)
      positive under all 8 but strict range includes zero        -> KEEP (extend only as a test)
      generous comparison negative, or strict range below zero
        and negative under at least half of the comparisons     -> END
      other brands negative under 6+ of 8 comparisons           -> MODIFY (it takes sales from our own brands)
      otherwise                                                 -> MODIFY / test (value depends on the comparison)
    """
    R = all_refs(E)
    k = kpis(E, ref)
    n = len(R)
    npos, nneg, ncann = int((R.net > 0).sum()), int((R.net < 0).sum()), int((R.other < 0).sum())
    gen = R.set_index('key').loc['main']
    st_ = R.set_index('key').loc[STRICT]
    span = f'{mad(st_.net, True)} on the strict comparison, {mad(gen.net, True)} on the ML baseline'
    lo, hi = R.net_12m.min(), R.net_12m.max()
    base = dict(R=R, k=k, npos=npos, n=n, span=span)
    if len(E) < 15:
        return dict(base, verb='Not enough evidence', tone='neutral', why=f'Only {len(E)} promotions in this selection.',
                    act='Widen the selection before deciding.')
    if st_.lo > 0:
        return dict(base, verb='Extend', tone='pos',
                    why=(f'It creates revenue even on the strict comparison ({mad(st_.net, True)}, range {mad(st_.lo, True)} to '
                         f'{mad(st_.hi, True)}), after the dip that follows and the effect on other brands; positive under {npos} of {n}.'),
                    act='Keep it running and offer it to similar customers.')
    if npos == n:
        return dict(base, verb='Keep', tone='pos',
                    why=(f'Positive under all {n} comparisons, {span}, but the strict comparison\'s range still includes zero '
                         f'({mad(st_.lo, True)} to {mad(st_.hi, True)}).'),
                    act='Keep it as it is; extend it to new customers only as a measured test.')
    if gen.net < 0 or (st_.hi < 0 and nneg * 2 >= n):
        return dict(base, verb='End', tone='neg',
                    why=(f'It loses revenue under {nneg} of {n} comparisons, {span}. Ending it would have changed the last 12 months by '
                         f'between {mad(-hi, True)} and {mad(-lo, True)} depending on the comparison.'),
                    act=f'Stop it and keep the {mad(k["given_12m"])} of discounts and free goods it cost over 12 months.')
    if ncann >= n - 2:
        return dict(base, verb='Modify', tone='neg',
                    why=(f'It lifts its own brand, but the same customers buy less of our other brands under {ncann} of {n} comparisons '
                         f'({mad(R.other.min(), True)} to {mad(R.other.max(), True)}). Net: {span}.'),
                    act='Restrict it to the customers or channel where other brands hold up, or cut the depth, then measure again.')
    return dict(base, verb='Modify', tone='neutral',
                why=(f'The value depends on what you compare with: {span}. Promo-free comparisons count every order placed under the offer '
                     f'as extra; the strict one only counts what beats this customer\'s normal buying.'),
                act='Do not renew it as is: cut the depth or narrow the target on a few customers, then measure again.')


# ---------------------------------------------------------------- what-if and model (same code as the pipeline)
def depth_whatif(brand, channel, new_depth):
    from whatif import depth_whatif as f
    return f(brand, channel, new_depth)


def gain(V, d, d_new, b):
    """Revenue change of a rate change on promo volume V: revenue = V(1-d), V' = V exp(b (d'-d)). Same as whatif.depth_whatif."""
    return V * np.exp(b * (d_new - d)) * (1 - d_new) - V * (1 - d)


def revenue_curve(row, depths):
    """Revenue change over 12 months at each depth (same formula as whatif.depth_whatif)."""
    V, d = row.promo_volume_l12, row.depth_now
    base = V * (1 - d)
    out = {}
    for nm, b in (('central', max(row.b, 0)), ('worst', max(row.b_hi, 0))):
        out[nm] = V * np.exp(b * (depths - d)) * (1 - depths) - base
    return out


def score(features):
    """P(worth it) and per-feature contributions (log-odds) for one promotion, with the saved LightGBM model."""
    from s3_model import CAT, NUM
    m, cats = model()
    X = pd.DataFrame([features])
    for c in CAT:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in NUM:
        X[c] = pd.to_numeric(X.get(c, np.nan), errors='coerce').astype(float)
    X = X[CAT + NUM]
    p = float(m.predict(X)[0])
    contrib = pd.Series(m.predict(X, pred_contrib=True)[0][:-1], index=CAT + NUM)
    return p, contrib


FEATURE_WORDS = {
    'pace26': 'how much this customer usually buys of the brand', 'past_roi_own': 'how its past promotions on this brand paid back',
    'BRAND': 'the brand', 'promo_share26': 'how much it already buys on promotion', 'threshold': 'the trigger threshold',
    'depth': 'the discount depth', 'month': 'the month', 'wk_since_order': 'weeks since its last order',
    'cust_pace26': 'the customer\'s total buying pace', 'channel': 'the channel', 'mechanic': 'the promotion type',
    'branch': 'the branch', 'buy_freq26': 'how often it orders the brand', 'zone': 'the price zone', 'summer': 'summer',
    'lvl26': 'its promo-free buying level', 'past_n': 'how many past promotions it had', 'n_brands': 'how many brands it buys',
    'scope': 'article or basket promotion', 'wk_since_promo': 'weeks since its last promotion', 'promos_52w': 'promotions in the last year',
    'ramadan': 'Ramadan', 'ACTIVITE': 'water or soda', 'pre_ramadan': 'the weeks before Ramadan', 'pre_adha': 'the weeks before Eid al-Adha',
    'value_threshold': 'a value (MAD) threshold'}


# ---------------------------------------------------------------- look
def logo_svg(size=34):
    with open(os.path.join(HERE, 'assets', 'logo.svg')) as f:
        s = f.read()
    return s.replace('width="40" height="40"', f'width="{size}" height="{size}"')


def logo_data_uri():
    with open(os.path.join(HERE, 'assets', 'logo.svg'), 'rb') as f:
        return 'data:image/svg+xml;base64,' + base64.b64encode(f.read()).decode()


FONT = "Geist, Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
MONO = "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

STYLE = f"""
<style>
@font-face {{ font-family: 'Geist'; src: url('app/static/Geist-Variable.woff2') format('woff2'); font-weight: 100 900; font-display: swap; }}
@font-face {{ font-family: 'Geist Mono'; src: url('app/static/GeistMono-Variable.woff2') format('woff2'); font-weight: 100 900; font-display: swap; }}
html, body, .stApp, [class*="css"], .stMarkdown, button, input, textarea, select, label {{
  font-family: {FONT} !important; -webkit-font-smoothing: antialiased; }}
.stApp {{ background: {BG}; color: {INK}; }}
/* no Streamlit chrome */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
.block-container {{ max-width: 1152px; padding: 24px 32px 48px !important; }}
[data-testid="stVerticalBlock"] {{ gap: 16px; }}
[data-testid="stHorizontalBlock"] {{ gap: 16px; }}
[data-testid="stElementContainer"]:has(> .stMarkdown style) {{ display: none; }}
h1, h2, h3, h4 {{ color: {INK}; font-family: {FONT} !important; }}
h1 {{ font-size: 32px !important; font-weight: 600 !important; letter-spacing: -0.04em !important; line-height: 40px !important; padding: 0 !important; margin: 0 !important; }}
h3 {{ font-size: 20px !important; font-weight: 600 !important; letter-spacing: -0.02em !important; line-height: 28px !important; padding: 0 !important; margin: 24px 0 0 !important; }}
.stMarkdown p {{ color: {INK}; font-size: 14px; line-height: 22px; margin: 0; }}
.num, .tile .val, .amt {{ font-variant-numeric: tabular-nums; }}

/* header: event logo top-left, client and organiser top-right */
.hdr {{ display:flex; align-items:center; gap: 16px; min-height: 56px; }}
.hdr .vsep {{ width:1px; height: 28px; background: {BORDER}; }}
.hdr .brand {{ display:flex; align-items:center; gap: 10px; }}
.hdr .word {{ font-size: 17px; line-height: 20px; font-weight: 600; letter-spacing: -0.02em; color: {NAVY}; }}
.hdr .crumb {{ font-size: 12px; line-height: 16px; color: {GREY}; }}
.hdr .right {{ margin-left: auto; display:flex; align-items:center; gap: 20px; }}
.hdr img {{ display:block; }}

/* nav: tabs with an underline, like Vercel */
.st-key-page {{ border-bottom: 1px solid {BORDER}; margin: 0 -32px; padding: 0 24px; }}
.st-key-page div[role="radiogroup"] {{ gap: 4px !important; flex-wrap: nowrap; }}
.st-key-page div[role="radiogroup"] > label {{ margin: 0 !important; padding: 8px 12px 12px !important; border-bottom: 2px solid transparent; border-radius: 0; }}
.st-key-page div[role="radiogroup"] > label > div:first-child {{ display: none !important; }}
.st-key-page div[role="radiogroup"] > label p {{ font-size: 14px !important; color: {GREY} !important; font-weight: 500 !important; }}
.st-key-page div[role="radiogroup"] > label:hover p {{ color: {INK} !important; }}
.st-key-page div[role="radiogroup"] > label {{ transition: border-color .15s ease; }}
.st-key-page div[role="radiogroup"] > label:has(input:checked) {{ border-bottom-color: {DEEP}; }}
.st-key-page div[role="radiogroup"] > label:has(input:checked) p {{ color: {NAVY} !important; font-weight: 600 !important; }}
/* selection bar */
.st-key-selbar {{ background: {SUBTLE}; border: 1px solid {BORDER} !important; border-radius: 8px; padding: 12px 16px 16px !important; }}
.st-key-selbar [data-testid="stHorizontalBlock"] {{ align-items: flex-end; }}

/* page head and section titles: one block each, so spacing is exact */
.ph {{ padding: 16px 0 4px; }}
.eyebrow {{ font-size: 12px; line-height: 16px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {DEEP}; margin-bottom: 8px; }}
.h1 {{ font-size: 32px; line-height: 40px; font-weight: 600; letter-spacing: -0.04em; color: {NAVY}; }}
.lede {{ color: {GREY}; font-size: 15px; line-height: 24px; max-width: 760px; margin-top: 8px; }}
.sec {{ padding-top: 24px; }}
.h3 {{ font-size: 20px; line-height: 28px; font-weight: 600; letter-spacing: -0.02em; color: {NAVY}; }}
.sec .note {{ margin-top: 4px; }}
.note {{ color: {GREY} !important; font-size: 13px !important; line-height: 20px !important; }}
.label {{ font-size: 12px; font-weight: 500; color: {GREY}; letter-spacing: .02em; margin-bottom: 4px; }}

/* cards and tiles */
.tile {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 8px; padding: 16px; height: 100%; position: relative;
         transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease; }}
.tile:hover {{ border-color: {SKY}; box-shadow: 0 4px 16px rgba(11,31,58,.06); transform: translateY(-1px); }}
.tile .spark {{ position: absolute; right: 16px; top: 16px; opacity: .9; }}
.tile .lab {{ font-size: 13px; color: {GREY}; font-weight: 500; margin-bottom: 8px; }}
.tile .val {{ font-size: 24px; line-height: 32px; font-weight: 600; letter-spacing: -0.03em; color: {NAVY}; }}
.tile .val.pos {{ color: {POS}; }} .tile .val.neg {{ color: {NEG}; }}
.tile .sub {{ font-size: 12px; line-height: 18px; color: {GREY}; margin-top: 4px; }}
.card {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 20px; background: {BG}; transition: border-color .15s ease, box-shadow .15s ease; }}
.card:hover {{ border-color: {SKY}; box-shadow: 0 4px 16px rgba(11,31,58,.06); }}
.badge {{ display:inline-block; font-size: 12px; font-weight: 600; line-height: 20px; padding: 0 8px; border-radius: 999px; }}
.badge.pos {{ color:{POS}; background:{POS_BG}; }} .badge.neg {{ color:{NEG}; background:{NEG_BG}; }} .badge.neutral {{ color:{AMBER}; background:{AMBER_BG}; }}
.reco .t {{ font-size: 15px; line-height: 24px; color: {INK}; margin-top: 12px; }}
.reco .amt {{ font-size: 32px; line-height: 40px; font-weight: 600; letter-spacing: -0.04em; color: {NAVY}; margin-top: 12px; }}
.reco .amt.neg {{ color: {NEG}; }}
.reco .rg {{ font-size: 13px; color: {GREY}; }}

/* action line closing each view */
.act {{ display:flex; gap: 12px; align-items:baseline; border: 1px solid {BORDER}; border-left: 3px solid {DEEP}; border-radius: 8px;
        padding: 12px 16px; background: linear-gradient(90deg, {MIST} 0%, {BG} 60%); }}
.act .k {{ flex:none; font-size: 12px; font-weight: 600; color: {DEEP}; text-transform: uppercase; letter-spacing: .06em; }}
.act .t {{ font-size: 14px; line-height: 22px; color: {INK}; }}
.act.warn {{ border-left-color: {TEAL}; background: linear-gradient(90deg, #E6F7F7 0%, {BG} 60%); }} .act.warn .k {{ color: {TEAL}; }}
.act.stop {{ border-left-color: {NAVY}; background: linear-gradient(90deg, {NEG_BG} 0%, {BG} 60%); }} .act.stop .k {{ color: {NAVY}; }}

/* tables (plain HTML, so spacing is exact) */
table.t {{ width: 100%; border-collapse: separate; border-spacing: 0; border: 1px solid {BORDER}; border-radius: 8px; overflow: hidden; font-size: 13px; }}
table.t th {{ text-align: left; font-weight: 500; color: {GREY}; background: {SUBTLE}; padding: 8px 12px; border-bottom: 1px solid {BORDER}; white-space: nowrap; }}
table.t td {{ padding: 8px 12px; border-bottom: 1px solid {BORDER}; color: {INK}; font-variant-numeric: tabular-nums; }}
table.t tr:last-child td {{ border-bottom: none; }}
table.t td.r, table.t th.r {{ text-align: right; }}
table.t tr.hl td {{ background: {MIST}; font-weight: 600; color: {NAVY}; }}
table.t tbody tr {{ transition: background .12s ease; }}
table.t tbody tr:hover td {{ background: {SUBTLE}; }}
table.t td.pos {{ color: {POS}; }} table.t td.neg {{ color: {NEG}; }}
.meter {{ background: #F2F2F2; border-radius: 999px; height: 6px; overflow:hidden; margin: 12px 0 8px; }}
.meter > div {{ height:100%; border-radius: 999px; }}

/* inputs */
.stSelectbox label p, .stSlider label p, .stRadio label p, .stSegmentedControl label p, div[data-testid="stWidgetLabel"] p {{
  font-size: 12px !important; font-weight: 500 !important; color: {GREY} !important; }}
div[data-baseweb="select"] > div {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 6px; min-height: 36px; font-size: 14px; }}
div[data-baseweb="select"] > div:hover {{ border-color: {LIGHT}; }}
div[data-testid="stButtonGroup"] button {{ background: {BG}; border: 1px solid {BORDER}; color: {GREY}; font-weight: 500; font-size: 13px; min-height: 36px;
  transition: background .15s ease, color .15s ease, border-color .15s ease; }}
div[data-testid="stButtonGroup"] button:hover {{ color: {INK}; border-color: {LIGHT}; }}
div[data-testid="stButtonGroup"] button[kind$="Active"], div[data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background: {NAVY} !important; border-color: {NAVY} !important; color: #FFF !important; }}
div[data-testid="stButtonGroup"] button[kind$="Active"] p, div[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color: #FFF !important; }}
div[data-testid="stPlotlyChart"] {{ border: 1px solid {BORDER}; border-radius: 8px; padding: 8px 8px 0; background: {BG}; }}
div[data-testid="stSlider"] [role="slider"] {{ background: {DEEP}; box-shadow: 0 0 0 4px rgba(29,78,216,.15); }}
div[data-testid="stPlotlyChart"]:hover {{ border-color: {SKY}; }}
div[data-testid="stPlotlyChart"] {{ transition: border-color .15s ease; }}

/* gentle entrance when a figure changes */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}
.tile, .card, .act, table.t {{ animation: rise .28s ease-out both; }}
@media (prefers-reduced-motion: reduce) {{ .tile, .card, .act, table.t {{ animation: none; }} }}

/* footer: credits strip, sources, JDC bottom-right */
.foot {{ margin-top: 48px; padding-top: 24px; border-top: 1px solid {BORDER}; }}
.credits {{ display:flex; align-items:center; gap: 16px; flex-wrap: wrap; }}
.credits .lab {{ font-size: 11px; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; color: {GREY}; }}
.credits .who {{ display:flex; align-items:center; gap: 8px; font-size: 13px; font-weight: 500; color: {NAVY};
                 padding: 4px 12px 4px 4px; border: 1px solid {BORDER}; border-radius: 999px; transition: border-color .15s ease, background .15s ease; }}
.credits .who:hover {{ border-color: {SKY}; background: {SUBTLE}; }}
.credits .av {{ width: 24px; height: 24px; border-radius: 999px; display:grid; place-items:center; font-size: 10px; font-weight: 600; color: #fff; letter-spacing: .02em; }}
.foot .row {{ display:flex; align-items:flex-end; gap: 24px; margin-top: 16px; }}
.foot .txt {{ font-size: 12px; line-height: 18px; color: {GREY}; flex: 1 1 auto; }}
.foot .txt code {{ font-family: {MONO}; font-size: 11.5px; background: {SUBTLE}; border: 1px solid {BORDER}; border-radius: 4px; padding: 1px 4px; color: {NAVY}; }}
.foot .jdc {{ display:block; flex: none; }}
</style>
"""

SPARK = None


def spark(vals, color=None, w=72, h=24):
    """Tiny inline trend line for a tile (idea taken from Matilde's app)."""
    v = [float(x) for x in vals]
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1
    pts = [(2 + i * (w - 4) / max(len(v) - 1, 1), h - 3 - (x - lo) / span * (h - 6)) for i, x in enumerate(v)]
    path = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    c = color or DEEP
    return (f'<svg class="spark" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polyline points="{path}" fill="none" stroke="{c}" '
            f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/><circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="2.5" '
            f'fill="{c}"/></svg>')


PLOT_LAYOUT = dict(
    font=dict(family="Geist, Inter, -apple-system, Helvetica Neue, Arial", size=12, color=GREY),
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=8, r=16, t=40, b=8),
    hoverlabel=dict(bgcolor='#FFFFFF', bordercolor=BORDER, font=dict(color=INK, size=12, family='Geist, Inter, Arial')),
    xaxis=dict(showgrid=False, linecolor=BORDER, tickcolor=BORDER, zeroline=False, title_font=dict(color=GREY, size=12)),
    colorway=SERIES,
    yaxis=dict(gridcolor='#F1F5F9', zeroline=False, linecolor='rgba(0,0,0,0)', title_font=dict(color=GREY, size=12)),
    legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='left', x=0, bgcolor='rgba(0,0,0,0)', font=dict(color=INK, size=12)),
)


def fig(f, h=320, **kw):
    f.update_layout(**PLOT_LAYOUT, height=h)
    if kw:
        f.update_layout(**kw)
    return f


def chart(f, h=320, **kw):
    st.plotly_chart(fig(f, h, **kw), width='stretch', config={'displayModeBar': False})


def tile(label, value, sub='', tone='', sp=''):
    return f'<div class="tile">{sp}<div class="lab">{label}</div><div class="val {tone}">{value}</div><div class="sub">{sub}</div></div>'


def tiles(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(tile(*it), unsafe_allow_html=True)


def head(eyebrow, title, lede=None):
    st.markdown(f'<div class="ph"><div class="eyebrow">{eyebrow}</div><div class="h1">{title}</div>'
                + (f'<div class="lede">{lede}</div>' if lede else '') + '</div>', unsafe_allow_html=True)


def section(title, note_text=None):
    st.markdown(f'<div class="sec"><div class="h3">{title}</div>' + (f'<div class="note">{note_text}</div>' if note_text else '') + '</div>',
                unsafe_allow_html=True)


def note(text):
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


def action(text, kind='do', label='Action'):
    cls = {'do': 'act', 'warn': 'act warn', 'stop': 'act stop'}[kind]
    st.markdown(f'<div class="{cls}"><div class="k">{label}</div><div class="t">{text}</div></div>', unsafe_allow_html=True)


def table(df, right=(), fmt=None, hl=None, tone=None):
    """Plain HTML table: exact spacing, tabular numbers. fmt: {col: callable}; hl: row index to highlight; tone: {col: callable -> 'pos'/'neg'/''}."""
    fmt, tone = fmt or {}, tone or {}
    h = ''.join(f'<th class="{"r" if c in right else ""}">{c}</th>' for c in df.columns)
    rows = []
    for i, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            txt = fmt[c](v) if c in fmt else ('–' if (isinstance(v, float) and np.isnan(v)) else v)
            cls = ' '.join(x for x in ['r' if c in right else '', tone[c](v) if c in tone else ''] if x)
            tds.append(f'<td class="{cls}">{txt}</td>')
        rows.append(f'<tr class="{"hl" if hl is not None and i == hl else ""}">{"".join(tds)}</tr>')
    st.markdown(f'<table class="t"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def img_uri(path):
    ext = os.path.splitext(path)[1].lstrip('.').replace('svg', 'svg+xml')
    with open(path, 'rb') as f:
        return f'data:image/{ext};base64,' + base64.b64encode(f.read()).decode()
