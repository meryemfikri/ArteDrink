"""Shared loaders for the promotion study. All money in MAD excluding VAT (CA_NET / 1.2).

Volume used everywhere = list-value volume V = value of every unit shipped (paid + free) at the list price
  V = rev + discount_value + free_goods_value
List prices are constant over the whole period (checked in invoice_lines: median UNITPRICE per article per
quarter never changes), so V is a real volume index that adds up across pack sizes.
Effective discount rate d = (discount + free goods) / V, so revenue = V x (1 - d).
"""
import os
import numpy as np
import pandas as pd

# Paths are set by run_pipeline.py through environment variables (defaults: <repo>/outputs/...).
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WORK_OUT = os.environ.get('DQ_WORK_OUT', os.path.join(ROOT, 'outputs', 'work'))
DATA = os.environ.get('DQ_DATA', os.path.join(ROOT, 'data'))
OUT = os.environ.get('DQ_STUDY_OUT', os.path.join(ROOT, 'outputs', 'study'))
CHARTS = os.environ.get('DQ_CHARTS', os.path.join(OUT, 'charts'))
os.makedirs(OUT, exist_ok=True)
os.makedirs(CHARTS, exist_ok=True)


def lines():
    L = pd.read_parquet(os.path.join(WORK_OUT, 'lines_clean.parquet'))
    for c in ['TYPE_CANAL', 'CodeClient', 'PRICELIST_CODE', 'CODE_PRODUIT', 'PRODUIT', 'BRAND', 'ACTIVITE', 'code']:
        L[c] = L[c].astype(object)
    L['give'] = L.disc_value + L.fg_value
    L['V'] = L.rev + L.give
    L['month'] = L.date.dt.to_period('M').dt.to_timestamp()
    return L


def calendar_monthly(months):
    cal = pd.read_csv(os.path.join(DATA, 'calendar_events.csv'))
    cal['event'] = cal.event.str.strip()
    cal['date'] = pd.to_datetime(cal.date)
    days = pd.DataFrame({'date': pd.date_range(months.min(), months.max() + pd.offsets.MonthEnd(0))})
    days['month'] = days.date.dt.to_period('M').dt.to_timestamp()
    days['ramadan'] = False
    for a, b in zip(cal[cal.event == 'Ramadan start'].date, cal[cal.event == 'Ramadan end'].date):
        days.loc[(days.date >= a) & (days.date <= b), 'ramadan'] = True
    days['pre_ramadan'] = False
    for a in cal[cal.event == 'Ramadan start'].date:
        days.loc[(days.date >= a - pd.Timedelta(days=14)) & (days.date < a), 'pre_ramadan'] = True
    days['eid_fitr'] = days.date.isin(cal[cal.event == 'Eid al-Fitr'].date)
    days['pre_adha'] = False
    for a in cal[cal.event == 'Eid al-Adha'].date.drop_duplicates():
        days.loc[(days.date >= a - pd.Timedelta(days=14)) & (days.date < a), 'pre_adha'] = True
    m = days.groupby('month')[['ramadan', 'pre_ramadan', 'eid_fitr', 'pre_adha']].mean().reset_index()
    m.columns = ['month', 'ramadan_share', 'pre_ramadan_share', 'eid_fitr_share', 'pre_adha_share']
    m['summer'] = m.month.dt.month.isin([6, 7, 8]).astype(float)
    m['moy'] = m.month.dt.month
    m['year'] = m.month.dt.year
    return m
