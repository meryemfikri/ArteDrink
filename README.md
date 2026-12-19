# ArteDrink: promotion baseline

Code only. The data is confidential and is not in this repository.

- `notebooks/cleaning_v2.ipynb`: builds the weekly customer × brand panel from the raw files. Every cleaning choice is logged with its reason, the rejected alternative and its impact (decision log). KPI definitions follow the team KPI dictionary.
- `notebooks/baseline_v2.ipynb`: the no-promotion baseline. Compares rules (incl. the team rule 3), linear and Poisson regression, LightGBM, XGBoost, a GRU sequence model and SARIMAX; metrics MAE, RMSE, WAPE, bias, F1; Test 2 (8-week windows, time split) and Test 1; SHAP and LIME.

Run order: put the raw files in `ArteDrink_Data/` next to `notebooks/`, run `cleaning_v2` with `SAVE = True`, then `baseline_v2`.
Requirements: pandas, numpy, scikit-learn, lightgbm, xgboost, statsmodels, shap, lime, torch, matplotlib.
