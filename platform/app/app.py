"""ArteDrink Promotion Intelligence platform.

    streamlit run app/app.py          (from the repository root, after python run_pipeline.py --data <case folder>)

One selection bar drives three pages: Explore, Prove, Decide & Act. Reads only the precomputed tables in
outputs/platform (or the folder in DQ_PLATFORM). See README.md.
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

st.set_page_config(page_title='ArteDrink · Promotion intelligence', page_icon=os.path.join(lib.HERE, 'assets', 'favicon.png'),
                   layout='wide', initial_sidebar_state='collapsed')
st.markdown(lib.STYLE, unsafe_allow_html=True)

A = os.path.join(lib.HERE, 'assets')


def logo(f, h, alt):
    return f'<img src="{lib.img_uri(os.path.join(A, f))}" alt="{alt}" style="height:{h}px;width:auto">'


# Logos by importance: the event top-left, the client and the organiser top-right, JDC smaller bottom-right (STYLE-v3.md).
st.markdown(f'<div class="hdr">{logo("partners/dataquest.png", 44, "DataQuest")}<span class="vsep"></span>'
            f'<div class="brand">{logo("drop.png", 30, "ArteDrink")}<div><div class="word">ArteDrink</div>'
            f'<div class="crumb">Promotion intelligence · 60 key accounts</div></div></div>'
            f'<div class="right">{logo("partners/eje.png", 40, "EMINES Junior Entreprise")}{logo("partners/artefact.png", 16, "Artefact")}</div></div>',
            unsafe_allow_html=True)

if not lib.ready():
    lib.head('Setup', 'Results not built yet', 'Run the pipeline once on the organisers\' data folder, then reload this page.')
    st.code('python run_pipeline.py --data "<folder with the case CSV files>"', language='bash')
    lib.note(f'Looked for results in {lib.PLATFORM}')
    st.stop()

PAGES = ['Explore', 'Prove', 'Decide & Act']
# The view lives in the link (idea taken from Matilde's app): copy the address to share a page and a selection.
if '_from_url' not in st.session_state:
    qp = st.query_params
    ok = {'page': PAGES, 'sel_brand': ['All brands', *lib.BRAND_NAMES], 'sel_channel': ['All channels', 'DIRECT', 'INDIRECT'],
          'sel_mech': ['All types', 'DISCOUNT', 'FREE_GOODS']}
    for k, allowed in ok.items():
        v = qp.get(k.replace('sel_', ''))
        if v in allowed:
            st.session_state[k] = v
    st.session_state['_from_url'] = True
page = st.radio('Page', PAGES, horizontal=True, label_visibility='collapsed', key='page')

D = lib.load()
from views import selection, explore, prove, decide  # noqa: E402

S = selection.bar(D)
st.query_params.update({'page': page, 'brand': S.brand or 'All brands', 'channel': S.channel or 'All channels', 'mech': S.mech or 'All types'})
{'Explore': explore.render, 'Prove': prove.render, 'Decide & Act': decide.render}[page](D, S)

m = D['meta']
TEAM = ['Ines Maneta', 'Soufiane Ech-chafiy', 'Matilde Matos', 'Mohamed Hajji', 'Meryem Fikri']   # shuffled, same weight, no roles
AV = [(lib.NAVY, '#fff'), (lib.DEEP, '#fff'), (lib.BLUE, '#fff'), (lib.TEAL, '#fff'), (lib.SKY, lib.NAVY)]
who = ''.join(f'<span class="who"><span class="av" style="background:{bg};color:{fg}">{"".join(w[0] for w in n.replace("-", " ").split()[:2])}</span>{n}</span>'
              for n, (bg, fg) in zip(TEAM, AV))
st.markdown(f'<div class="foot"><div class="credits"><span class="lab">Team</span>{who}</div>'
            f'<div class="row"><div class="txt">DataQuest by EMINES Junior Entreprise, in partnership with Artefact. Every figure is read from tables '
            f'rebuilt from the case data ({m["lines"]:,} sales lines, Jan Y1 to Feb Y4, built {m["built_at"]}): '
            f'<code>python run_pipeline.py --data &lt;folder&gt;</code>. Revenue excluding VAT, never profit: the data has no costs.</div>'
            f'<div class="jdc">{logo("partners/jdc.png", 22, "JDC")}</div></div></div>', unsafe_allow_html=True)
