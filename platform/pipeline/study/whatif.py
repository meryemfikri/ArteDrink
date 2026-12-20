"""What-if helpers for the platform (no data needed beyond study/out tables).

revenue = V x (1 - d);  new volume V' = V x exp(b x (d_new - d))
b = depth response (semi-elasticity) from step 1; range uses b = max(estimate, 0) (central) and max(upper 95%, 0) (worst).
"""
import json
import os
import numpy as np
import pandas as pd

OUT = os.environ.get('DQ_STUDY_OUT', os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'study'))


def depth_whatif(brand, channel, new_depth):
    """Revenue change over 12 months if the promo depth of brand x channel moves to new_depth (0-1)."""
    t = pd.read_csv(f'{OUT}/reco_depth_cuts.csv')
    r = t[(t.BRAND == brand) & (t.channel == channel)].iloc[0]
    def dR(b):
        return r.promo_volume_l12 * np.exp(b * (new_depth - r.depth_now)) * (1 - new_depth) - r.promo_volume_l12 * (1 - r.depth_now)
    return dict(depth_now=r.depth_now, new_depth=new_depth, gain_central=dR(max(r.b, 0)), gain_worst=dR(max(r.b_hi, 0)),
                b=r.b, b_hi=r.b_hi, b_source=r.b_source, verdict=r.verdict)


def score_promotion(features: dict):
    """P(worth it) for a promotion described by the model's features (see s3_model.CAT + NUM)."""
    import lightgbm as lgb
    from s3_model import CAT, NUM
    m = lgb.Booster(model_file=f'{OUT}/promo_worth_model.txt')
    cats = json.load(open(f'{OUT}/promo_worth_model_categories.json'))
    X = pd.DataFrame([features])
    for c in CAT:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in NUM:
        X[c] = pd.to_numeric(X.get(c, np.nan), errors='coerce').astype(float)
    return float(m.predict(X[CAT + NUM])[0])


if __name__ == '__main__':
    print(depth_whatif('SLV', 'INDIRECT', 0.048))
    print(depth_whatif('MNT', 'DIRECT', 0.096))
