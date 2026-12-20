"""Step 7: Test 1 on the headline recommendation (cut the SLV discount rate for wholesalers, 9.5% -> 4.8%).

KPI (same under every comparison): revenue change over 12 months on the SLV volume wholesalers bought on promo
in the last 12 months, MAD excl. VAT:  dR = V exp(b (d' - d)) (1 - d') - V (1 - d).
What changes between comparisons: how the volume response b is measured.
Alternative explanation tested: "volume looks unresponsive only because big orders and discounts move together
(thresholds)", and its mirror "SLV's own offer never moved, so we cannot see SLV's response".
Decision criterion: the cut holds if the KPI stays above 0 at the upper end of the 95% range of b.
"""
import json
import numpy as np
import pandas as pd
from common import OUT

cuts = pd.read_csv(f'{OUT}/reco_depth_cuts.csv')
el = pd.read_csv(f'{OUT}/elasticity.csv')
r = cuts[(cuts.BRAND == 'SLV') & (cuts.channel == 'INDIRECT')].iloc[0]
V, d, dn = r.promo_volume_l12, r.depth_now, r.depth_new
be = -np.log(1 - d) / d


def dR(b):
    return float(V * np.exp(b * (dn - d)) * (1 - dn) - V * (1 - d))


def row(name, spec, group, note, naive=False):
    x = el[(el.spec == spec) & (el.group == group)].iloc[0]
    b = x.b_naive if naive and pd.notna(x.get('b_naive')) else x.b
    if naive and pd.isna(b):
        b = (x.lo + x.hi) / 2
    lo, hi = x.lo, x.hi
    c, w = dR(max(b, 0)), dR(max(hi, 0))
    verdict = 'holds' if w > 0 else ('reverses' if c < 0 else 'uncertain')
    return dict(comparison=name, how_b_is_measured=note, b=float(b), b_lo=float(lo), b_hi=float(hi),
                gain_central=c, gain_worst=w, verdict=verdict)


rows = [
    row('A. Offer in force, all wholesalers (our plan)', 'A_main_channel', 'INDIRECT',
        'monthly volume vs the depth other wholesalers got that month, pair + season + year effects'),
    row('B. Offer in force, SLV customers (both channels)', 'C_offer_all_lines', 'SLV',
        'same model on SLV customers, offer read on all promo lines'),
    row("C. SLV wholesalers' own estimate", 'A_main_bc', 'SLV_INDIRECT',
        'SLV wholesalers only: their offer moved by 0.4 point, so the range is very wide'),
    row('D. Order by order (how promo reports read it)', 'E_naive_own_discount', 'SLV',
        "each order's own discount vs its size: bigger orders earn the threshold discount", naive=True),
]
res = dict(recommendation='Cut the SLV discount rate for wholesalers from {:.1%} to {:.1%}'.format(d, dn),
           kpi='12-month revenue change on SLV wholesaler promo volume, MAD excl. VAT', breakeven_b=float(be),
           promo_volume=float(V), money_given=float(r.money_given_l12), rows=rows,
           alternative_explanation='The flat response could be an artefact of thresholds, or SLV may react '
                                   'differently from other wholesale brands at a rate it has never had (4.8%).',
           verdict='Holds wherever the response is measured on the offer (A, B: worst case still positive). '
                   'Reverses only order by order (D), which mixes the discount with the order size the threshold '
                   'rewards. SLV alone cannot decide (C), so the cut starts on half the SLV wholesalers with a '
                   'stop-loss.')
json.dump(res, open(f'{OUT}/test1_headline.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
print('break-even b', round(be, 3))
