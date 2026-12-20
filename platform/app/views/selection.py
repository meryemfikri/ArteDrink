"""The one selection bar that drives every page: brand, channel, promotion type, promotion code."""
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import lib

ALL_B, ALL_C, ALL_T, ALL_K = 'All brands', 'All channels', 'All types', 'All codes'


@dataclass
class Sel:
    brand: str | None
    channel: str | None
    mech: str | None
    code: str | None
    episodes: pd.DataFrame      # short promotions (12 weeks or less) in the selection
    label: str

    @property
    def segment(self):
        """True when one brand and one channel are chosen (what the what-if, the score and the plan work on)."""
        return self.brand is not None and self.channel is not None


def bar(D):
    E = D['episodes_app']
    brands = [ALL_B] + sorted(E.BRAND.unique(), key=lambda b: list(lib.BRAND_NAMES).index(b) if b in lib.BRAND_NAMES else 99)
    st.session_state.setdefault('sel_brand', 'SLV')
    st.session_state.setdefault('sel_channel', 'INDIRECT')
    box = st.container(key='selbar')
    c1, c2, c3, c4 = box.columns([1.1, 1.25, 1.25, 1.6])
    b = c1.selectbox('Brand', brands, key='sel_brand', format_func=lambda x: lib.BRAND_NAMES.get(x, x))
    ch = c2.segmented_control('Channel', [ALL_C, 'DIRECT', 'INDIRECT'], key='sel_channel',
                              format_func=lambda x: {'DIRECT': 'Direct', 'INDIRECT': 'Wholesalers', ALL_C: 'All'}[x]) or ALL_C
    mt = c3.segmented_control('Promotion type', [ALL_T, 'DISCOUNT', 'FREE_GOODS'], key='sel_mech', default=ALL_T,
                              format_func=lambda x: {'DISCOUNT': '% discount', 'FREE_GOODS': 'Free goods', ALL_T: 'All'}[x]) or ALL_T
    sub = E[~E.always_on]
    if b != ALL_B:
        sub = sub[sub.BRAND == b]
    if ch != ALL_C:
        sub = sub[sub.channel == ch]
    if mt != ALL_T:
        sub = sub[sub.mechanic == mt]
    vc = sub.code.value_counts()
    codes = [ALL_K] + [c for c in vc.index if vc[c] >= 5]
    if st.session_state.get('sel_code') not in codes:
        st.session_state['sel_code'] = ALL_K
    k = c4.selectbox('Promotion code', codes, key='sel_code', help='Codes with 5 or more promotions in this selection.')
    if k != ALL_K:
        sub = sub[sub.code == k]
    label = ' · '.join(x for x in [lib.BRAND_NAMES.get(b, b), {'DIRECT': 'Direct', 'INDIRECT': 'Wholesalers'}.get(ch, 'all channels'),
                                   lib.MECH.get(mt, 'all types'), None if k == ALL_K else k] if x)
    return Sel(None if b == ALL_B else b, None if ch == ALL_C else ch, None if mt == ALL_T else mt, None if k == ALL_K else k, sub, label)
