# ArteDrink · Promotion Intelligence

DataQuest 2026 (Artefact × EMINES Junior Entreprise). An interactive platform that tells ArteDrink's sales managers
which promotions create revenue, which ones only pay for orders that would have come anyway, and what to change,
with the value of every decision in MAD and its range.

One selection bar (brand, channel, promotion type, promotion code) drives three pages:

| Page | What it shows for the selection |
|---|---|
| **Explore** | Promotion money +74% vs revenue +21% (Y1 → Y3), revenue vs promotion money, where the money goes by brand, channel or promotion type |
| **Prove** | Actual sales vs the no-promotion baseline before, during and after; net extra revenue with range; Test 1 (two comparisons, holds / reverses / uncertain); return per dirham given; Test 2 (models vs simple rules, with ranges) |
| **Decide & Act** | The 12-month plan with range; the recommendation for the selection; the discount what-if; the ML score of a promotion before launch, with its top reasons |

Every view ends with a one-line action. The link in the address bar keeps the page and the selection, so a view
can be shared. Every number on screen is read from tables the pipeline rebuilds from the
organisers' data; none is typed by hand. Revenue only, excluding VAT: the data has no costs, so nothing here is profit.

**Pitch demo:** open **Decide & Act** (the top bar starts on *SLV water · Wholesalers*) → **Discount what-if**: 9.5% → 4.8%
gives +45.1k MAD a year, +12.0k in the cautious case. Change *Volume response measured on* to *This brand in this
channel*: the cautious case drops to about −377k and the platform explains why (SLV's own rate barely moved, so the
response cannot be measured there): Test 1.
**Backup:** **Prove**, top bar *VVR water · Wholesalers*: *Return per dirham given* shows −4.5 (whole range below zero);
switch Channel to *Direct*: 0.6 (range crosses zero).

## Run it

You need Python 3.11 or newer (tested with 3.13).

### Open the platform on results already built (`arteDrink-platform-run.zip`)

Windows (PowerShell):
```powershell
cd arteDrink-platform
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
streamlit run app/app.py
```
Mac / Linux:
```bash
cd arteDrink-platform
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
streamlit run app/app.py
```
The browser opens at http://localhost:8501. The app only listens on this machine (`.streamlit/config.toml`).
Always launch from the repository folder so the theme and font load.

### Rebuild everything from the organisers' data (one command)

Put the five CSV files exactly as supplied (`sales_rows.csv`, `invoice_head.csv`, `invoice_lines.csv`,
`promo_details.csv`, `calendar_events.csv`) in any folder, then:

```bash
pip install -r requirements.txt
python run_pipeline.py --data "<path to that folder>"      # about 2 minutes, writes ./outputs
streamlit run app/app.py
```
Windows example: `python run_pipeline.py --data "C:\Users\me\Downloads\dataquest_data"`.

Options: `--out <folder>` to write elsewhere (then set `DQ_PLATFORM=<folder>/platform` before `streamlit run`),
`--from <step>` to rerun from one step (`prep`, `baseline`, `impact`, `candidates`, `app_data`, `study`, `plan`, `export`).
Results are deterministic: two rebuilds on the same data give the same numbers (fixed seeds).

Check that every page renders without an error: `python tests/smoke_test.py`.

## What the pipeline does

| Step | Script | Output |
|---|---|---|
| Cleaning + weekly panel | `pipeline/work/prep.py` | team's cleaning rules: trimmed text, March 2018 dropped, returns kept, codes recovered for promotional lines without one, revenue excl. VAT; customer × brand × week panel with Ramadan / Eid / summer flags |
| Baseline (Test 2) | `pipeline/work/baseline.py` | LightGBM (Poisson) and rules trained on promo-free weeks before March 2017, tested on the next 12 months on 8-week windows; the blend 50% LightGBM + 50% last-8-weeks rule is the ML baseline |
| Impact | `pipeline/work/impact.py` | promotion episodes (consecutive promo weeks + 4 after), net incremental revenue under 8 comparisons, placebo windows (ordinary orders) |
| Test 1 candidates | `pipeline/work/candidates.py` | the same KPI under every comparison for the decision candidates |
| App tables | `pipeline/work/app_data.py` | episode and weekly tables for the Prove page |
| Study | `pipeline/study/s1…s5` | depth response (Poisson panel, offer in force for other customers), value score per promotion, "worth it" LightGBM classifier vs rules (AUC, time split), recommendations, charts |
| Plan | `pipeline/study/s6_plan.py`, `s7_test1.py` | combined 12-month plan with no double counting, 10,000 joint draws, roll-out and test design; Test 1 on the headline decision |
| Export | `pipeline/export.py` | the small tables the platform reads, in `outputs/platform/` |

Why gradient-boosted trees: weekly sales are mostly zeros with a few large orders, and the effect of Ramadan, Eid and
summer differs by customer and brand; trees with a Poisson loss fit that without hand-made interaction terms. Both
models are checked against simple rules on the same held-out cases with error ranges (Prove → Model check).

## Repository layout

```
app/                 the Streamlit platform (app.py, lib.py, views/, assets/ logos, static/ Geist font, OFL licence)
pipeline/work/       cleaning, panel, baseline, impact, Test 1 tables
pipeline/study/      depth response, value score, model, recommendations, plan
pipeline/export.py   tables for the platform
run_pipeline.py      one command for all of the above
tests/smoke_test.py  headless check of every page
.streamlit/          theme (light, blue scale shared with the deck, Geist) and local-only server settings
outputs/             created by the pipeline, never committed
```

## Team

Ines Maneta · Soufiane Ech-chafiy · Matilde Matos · Mohamed Hajji · Meryem Fikri.
DataQuest by EMINES Junior Entreprise, in partnership with Artefact. Logos are the organisers' official files.

## Confidentiality

The case data is confidential. This repository contains code only: no raw data and no table derived from it
(`outputs/` and any CSV are ignored by git). The tables in `outputs/` are still derived from the case data: keep them
on the team's machines, and never push this repository, or the run zip, to a public place.
