"""Step 5: charts (PNG) from the study tables. Run after s1-s4."""
import ast
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import OUT, CHARTS

INK, GREY, POS, NEG = '#1d1d1f', '#a1a1a6', '#1f6f5c', '#b3261e'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': GREY, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'figure.dpi': 160})


def tup(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def elasticity():
    t = pd.read_csv(f'{OUT}/elasticity.csv')
    a = t[t.spec == 'A_main_BRAND'].set_index('group')
    n = t[t.spec == 'E_naive_own_discount'].set_index('group')
    brands = ['MNT', 'SLV', 'BRZ', 'PRL', 'VVR', 'ZST', 'FZO']
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(brands))
    ax.errorbar(n.loc[brands, 'b_naive'], y + 0.15, xerr=[n.loc[brands, 'b_naive'] - n.loc[brands, 'lo'],
                n.loc[brands, 'hi'] - n.loc[brands, 'b_naive']], fmt='o', color=GREY, label='Order by order (threshold trap)')
    ok = [x for x in brands if x != 'SLV']
    yo = np.array([brands.index(x) for x in ok])
    lo, hi, b = a.loc[ok, 'lo'].clip(-20, 20), a.loc[ok, 'hi'].clip(-20, 20), a.loc[ok, 'b'].clip(-20, 20)
    ax.errorbar(b, yo - 0.15, xerr=[b - lo, hi - b], fmt='o', color=POS, label='Offer in force (our estimate)')
    ax.text(-19.5, brands.index('SLV') - 0.3, 'SLV: offer never changed, cannot measure', color=POS, fontsize=8)
    ax.axvline(1.05, color=NEG, lw=1, ls='--')
    ax.text(1.4, -0.75, 'break-even +1.05%', color=NEG, fontsize=8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(y, brands); ax.set_xlim(-20, 20); ax.set_ylim(-1, len(brands) - 0.4)
    ax.set_xlabel('% more volume for +1 point of discount (95% range)')
    ax.set_title('Deeper discounts do not sell more, except FZO', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{CHARTS}/1_elasticity.png'); plt.close(fig)


def profiles():
    p = pd.read_csv(f'{OUT}/brand_profiles.csv').set_index('BRAND')
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=False)
    for ax, b, note in zip(axes, ['MNT', 'VVR', 'PRL'], ['everyday water', 'grew with a 24% deal', 'sells without promo']):
        v = [p.loc[b, f'rev_{y}'] / 1e3 for y in (2015, 2016, 2017)]
        ax.bar(['Y1', 'Y2', 'Y3'], v, color=POS if b == 'PRL' else (NEG if b == 'VVR' else INK), width=0.6)
        ax.set_title(f'{b}: {note}', loc='left', fontsize=10, fontweight='bold')
        ax.text(0, max(v) * 1.02, f"{p.loc[b, 'promo_share_rev_l12']:.0%} of revenue on promo, "
                f"{p.loc[b, 'discount_rate_l12']:.1%} rate", fontsize=8, color=INK)
        ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel('Revenue, k MAD' if b == 'MNT' else '')
    fig.tight_layout(); fig.savefig(f'{CHARTS}/2_brand_profiles.png'); plt.close(fig)


def score():
    t = pd.read_csv(f'{OUT}/score_brand_channel.csv')
    t['lo'] = t.roi_95.apply(lambda x: tup(x)[0]); t['hi'] = t.roi_95.apply(lambda x: tup(x)[1])
    t = t.sort_values('roi')
    lab = t.BRAND + ' ' + t.channel.str.lower().replace({'direct': 'direct', 'indirect': 'wholesalers'})
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    y = np.arange(len(t))
    col = [NEG if h < 0 else (POS if l >= 1 else GREY) for l, h in zip(t.lo, t.hi)]
    ax.hlines(y, t.lo.clip(-25, 40), t.hi.clip(-25, 40), color=col, lw=2)
    ax.scatter(t.roi.clip(-25, 40), y, color=col, zorder=3)
    ax.axvline(0, color=GREY, lw=0.6); ax.axvline(1, color=POS, lw=0.8, ls='--')
    ax.set_yticks(y, lab); ax.set_xlim(-25, 40)
    ax.set_xlabel('Extra revenue per MAD given (net of cannibalisation and free goods, 95% range)')
    ax.set_title('Promotion value by brand and channel', loc='left', fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{CHARTS}/3_value_score.png'); plt.close(fig)


def model():
    r = json.load(open(f'{OUT}/model_results.json'))
    names = [('p_model', 'LightGBM model'), ('p_pair', "Rule: customer's past hit rate"), ('p_segment', 'Rule: segment hit rate')]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    for i, (k, nm) in enumerate(names):
        lo, hi = r[k]['auc_95']
        ax.hlines(i, lo, hi, color=POS if k == 'p_model' else GREY, lw=3)
        ax.scatter(r[k]['auc'], i, color=POS if k == 'p_model' else INK, zorder=3)
        ax.text(hi + 0.005, i, f"{r[k]['auc']:.2f}", va='center', fontsize=9)
    ax.set_yticks(range(3), [n for _, n in names]); ax.invert_yaxis(); ax.set_xlim(0.5, 0.85)
    ax.set_xlabel('AUC on the last 12 months (95% range)'); ax.set_title('Model vs rules', loc='left', fontweight='bold')
    ax = axes[1]
    kh = r['p_model']['keep_half']
    ax.bar(['Kept half', 'Dropped half'], [kh['kept_roi'], kh['dropped_roi']], color=[POS, GREY], width=0.6)
    for i, v in enumerate([kh['kept_roi'], kh['dropped_roi']]):
        ax.text(i, v + 0.1, f'{v:.1f}', ha='center')
    ax.set_ylabel('Own-brand extra revenue per MAD given')
    ax.set_title('Keep the half the model ranks highest', loc='left', fontweight='bold', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{CHARTS}/4_model.png'); plt.close(fig)


def cuts():
    t = pd.read_csv(f'{OUT}/reco_depth_cuts.csv')
    t = t[t.recommend_cut].sort_values('gain_central')
    lab = t.BRAND + ' ' + t.channel.str.lower().replace({'indirect': 'wholesalers'}) + \
        ' ' + (t.depth_now * 100).round(1).astype(str) + '% to ' + (t.depth_new * 100).round(1).astype(str) + '%'
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(t))
    ax.barh(y, t.gain_central / 1e3, color=POS, height=0.55, label='Central (no volume response)')
    ax.barh(y, t.gain_worst / 1e3, color=INK, height=0.25, label='Worst case (upper 95% response)')
    ax.set_yticks(y, lab); ax.set_xlabel('Revenue gain over 12 months, k MAD')
    fig.suptitle(f"Cut the rate, keep the offer: +{t.gain_central.sum() / 1e3:.0f}k MAD a year "
                 f"(worst case +{t.gain_worst.sum() / 1e3:.0f}k)", x=0.02, ha='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout(); fig.savefig(f'{CHARTS}/5_depth_cuts.png'); plt.close(fig)


if __name__ == '__main__':
    elasticity(); profiles(); score(); model(); cuts()
    print('charts written to', CHARTS)
