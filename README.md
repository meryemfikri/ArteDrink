# ArteDrink: promotion intelligence

DataQuest 2026 (Artefact × EMINES Junior Entreprise). This repository measures the net incremental revenue of ArteDrink's promotions against a no-promotion baseline and turns it into decisions.

Code only. The data is confidential and is not in this repository. All money is in MAD excluding VAT. The data has no costs, so every figure is revenue, never profit.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | The data cleaning and the baseline study |
| `platform/` | The end-to-end pipeline and the Streamlit decision platform (Explore, Prove, Decide & Act) |
| `docs/` | `ArteDrink_presentation.pdf`: the pitch presentation. `platform_demo.mp4`: a 48-second walk through the platform. `ArteDrink_KPI_dictionary.xlsx`: definition, formula, source columns, assumptions, limits and action of each KPI |

### Notebooks

- `cleaning_v2.ipynb` builds the weekly customer × brand panel from the raw files. Each cleaning choice is logged with its reason, the alternative rejected and its effect on rows and revenue. KPIs follow the KPI dictionary.
- `baseline_v2.ipynb` builds the no-promotion baseline. It compares rules (including the team rule 3), linear and Poisson regression, LightGBM, XGBoost, a GRU sequence model and SARIMAX, scored on MAE, RMSE, WAPE, bias and F1. It runs Test 2 (8-week windows, time split) and Test 1 (usual-pace reference), and explains the model with SHAP and LIME.

Run order: put the raw files in `ArteDrink_Data/` next to `notebooks/`, run `cleaning_v2` with `SAVE = True`, then `baseline_v2`.

Requirements: pandas, numpy, scikit-learn, lightgbm, xgboost, statsmodels, shap, lime, torch, matplotlib, openpyxl.

### Platform

See [`platform/README.md`](platform/README.md) for the pages and the run instructions. In short:

```bash
cd platform
pip install -r requirements.txt
python run_pipeline.py --data "<folder with the five organiser CSV files>"   # writes ./outputs
streamlit run app/app.py
```

The app only listens on the local machine. `outputs/` and all CSV and parquet files are ignored by git.

## Main results

- Chosen baseline: LightGBM trained on all weeks with the promotion inputs, predicting with those inputs set to 0. On Test 2 it has 8.8 MAD less error per case than the team rule (95% range −15.7 to −2.2), with no significant bias.
- Seven of the fourteen brand × channel segments have fewer than 60 weeks with an order and no promotion in three years. Decisions there rest on the customer's usual pace (Test 1).
- Under that reference, SLV, VVR and MNT direct give back less than 1 MAD per MAD given; PRL gives back 3 to 18.
