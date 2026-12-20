"""Headless check: every page renders without an exception, including the selections used in the pitch.
    python tests/smoke_test.py          (needs outputs/platform, or DQ_PLATFORM)"""
import os
import sys
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, 'app', 'app.py')
SEG = 'SLV water · Wholesalers'


def run(name, page, *steps):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.radio(key='page').set_value(page).run()
    for s in steps:
        s(at)
        at.run()
    errs = [e.value for e in at.exception]
    print(f'{name:44s} {"OK" if not errs else "ERROR"}')
    for e in errs:
        print('   ', str(e)[:2000])
    return not errs


def sel(brand=None, channel=None, mech=None):
    def f(at):
        if brand:
            at.selectbox(key='sel_brand').set_value(brand)
        if channel:
            at.segmented_control(key='sel_channel').set_value(channel)
        if mech:
            at.segmented_control(key='sel_mech').set_value(mech)
    return f


CHECKS = [
    ('Explore (default SLV · Wholesalers)', 'Explore'),
    ('Explore, all brands, by promotion type', 'Explore', sel('All brands', 'All channels'),
     lambda at: at.segmented_control(key='ex_by').set_value('Promotion type')),
    ('Prove (default)', 'Prove'),
    ('Prove, ML baseline comparison', 'Prove', lambda at: at.segmented_control(key='pv_ref').set_value('main')),
    ('Prove backup demo: VVR · Wholesalers', 'Prove', sel('VVR', 'INDIRECT')),
    ('Prove backup demo: VVR · Direct', 'Prove', sel('VVR', 'DIRECT')),
    ('Prove, all brands and channels', 'Prove', sel('All brands', 'All channels')),
    ('Prove, free goods only', 'Prove', sel(mech='FREE_GOODS')),
    ('Decide (default)', 'Decide & Act'),
    ('Decide main demo: response on this brand', 'Decide & Act',
     lambda at: at.radio(key=f'wi_src_{SEG}').set_value('brand x channel')),
    ('Decide, slider moved', 'Decide & Act', lambda at: at.slider(key=f'wi_rate_{SEG}').set_value(3.0)),
    ('Decide, MNT · Direct', 'Decide & Act', sel('MNT', 'DIRECT')),
    ('Decide, all brands (no segment)', 'Decide & Act', sel('All brands')),
]

if __name__ == '__main__':
    ok = all([run(*c) for c in CHECKS])
    sys.exit(0 if ok else 1)
