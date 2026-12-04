# Final phase: model results, explainability and dashboards

| Path | What it is |
|---|---|
| `notebooks/10_final_model.ipynb` | Final model on CPU: same 52 predictors and seed-42 split as the team's GPU work; one evaluation on the 155,256 held-back test loans; LendingClub grade benchmark; model without PCA for explainability; gradient-boosting comparison; all ML figures (`figures/ml/`) |
| `outputs/results.json` | Every number quoted on the slides |
| `outputs/test_predictions.parquet` | Test loans with risk score, decile, outcome, key features and top-3 reasons (feeds the Dash dashboard; also exported as CSV, not committed) |
| `outputs/feature_importance.csv`, `outputs/numeric_coefficients.csv` | Permutation importance and standardised coefficients |
| `dash_dashboard/app.py` | Dashboard 2 (Plotly Dash): loan risk explorer with a live cut-off slider, filters, cost curve, outcomes per 1,000 applicants, risk deciles, state map, feature importance, riskiest loans with reasons |
| `teammate_classification/` | The team's GPU classification handoff (loader, cuML grid search, out-of-fold scores) and dashboard 1 (Streamlit), with labels corrected and an approve-everyone baseline added |

## Run

The cleaned input is the team's Part A file `loans_clean.parquet` (776,276 finished loans × 76 columns). Point to it with `LC_CLEAN_PARQUET` or `"clean_parquet"` in `local_config.json`.

```bash
jupyter nbconvert --to notebook --execute --inplace final/notebooks/10_final_model.ipynb
```

```bash
python final/dash_dashboard/app.py
```

```bash
python -m streamlit run final/teammate_classification/streamlit_dashboard/app.py
```

Requires pandas, pyarrow, scikit-learn, matplotlib, seaborn, plotly, dash and streamlit.
