# M3/src

Python code of the module 3 project: forecasting China's crude oil import basket.

| Script | Purpose | Outputs (not versioned) |
|---|---|---|
| `prepare_data.py` | Builds the balanced monthly Region × Crude quality panel, merges supply and market variables, checks that shares sum to 100% | – |
| `ARIMAX_test.py` | One ARIMAX(1,0,0) model per category with exogenous supply and price variables | `arimax_sktime_outputs/` |
| `RandomForest_model.py` | Global Random Forest via sktime tabular reduction (12-month window) | `rf_train_test_outputs/` |
| `XGBoost_model.py` | Global XGBoost via sktime tabular reduction | `xgboost_train_test_outputs/` |
| `ROCKET_forecast.py` | ROCKET regression on 36-month multivariate windows | `rocket_train_test_outputs/` |
| `RandomForest_Feature_Importance.py` | Permutation importance of each feature for the Random Forest | `feature_importance_outputs/` |

All model scripts call `prepare_data.prepare_forecasting_data()`, then evaluate a
rolling one-month-ahead forecast on the training and test periods.

## Missing modules

`prepare_data.py` imports three private extraction modules that are not part of this
repository: `extract_kpler`, `extract_kpler_supply` and `extract_market_spreads`. They
query licensed data. To run the scripts, provide modules with the same function names
that return DataFrames with the columns listed in `prepare_data.py`.

## Run

```bash
python -m pip install -r ../requirements.txt
python RandomForest_model.py
```
