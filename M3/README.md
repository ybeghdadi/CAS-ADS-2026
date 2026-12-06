# Module 3: Data Analysis and Machine Learning

**Project: forecasting China's crude oil import basket**

## Objective

Forecast, one month ahead, the **share of each crude category** (pair
*Origin region × Crude quality*) in China's monthly crude oil imports. The target
variable is `BasketShare`. For a given month, the shares of all categories sum to 100%.

Four model families are compared using the same evaluation protocol:

| Script | Model | Approach |
|---|---|---|
| `ARIMAX_test.py` | ARIMAX (AR(1) + exogenous variables) | One model per category (`sktime`) |
| `RandomForest_model.py` | Random Forest | Global model via tabular reduction (`sktime.make_reduction`) |
| `XGBoost_model.py` | XGBoost | Global model via tabular reduction |
| `ROCKET_forecast.py` | ROCKET | Multivariate time series regression (36-month windows) |
| `RandomForest_Feature_Importance.py` | Random Forest | Permutation feature importance |

## Data used (not published)

- **Chinese imports** by region and crude quality (Kpler)
- **Global supply** by region and quality, in loading month M-1 (Kpler)
- **Market prices** (S&P Global): WTI, Brent, Dubai and their spreads, lagged by one
  month

Features are aligned with the information available at forecast time, so there is no
look-ahead bias.

> **Confidentiality.** The data comes from licensed sources and internal databases. The
> extraction modules (`extract_kpler.py`, `extract_kpler_supply.py`,
> `extract_market_spreads.py`), connection files and all datasets are **not included**
> in this repository. The scripts are published to document the methodology. To run
> them, you need extraction modules that return DataFrames with the columns described
> in `prepare_data.py`.

## Pipeline

```text
extract_* (private) ──► prepare_data.prepare_forecasting_data()
                          │  complete monthly panel Region × Quality × Month
                          │  checks: shares in [0, 1], sum = 100% per month
                          ▼
     ┌────────────┬───────────────┬──────────────┬──────────────┐
     ARIMAX       Random Forest   XGBoost        ROCKET
     └────────────┴───────────────┴──────────────┴──────────────┘
                          ▼
     rolling one-month-ahead forecasts, normalised to sum to 100%
     metrics: MAE and RMSE (percentage points), R²
```

## Evaluation protocol

- **Chronological split**: training up to June 2025, testing afterwards.
- **Rolling one-month-ahead forecast**: for each evaluated month, the model is refitted
  on earlier months only, then predicts the next month.
- The last 12 training months are evaluated with the same method, to compare stability
  between training and test.
- Negative predictions are clipped to 0, then renormalised so the basket sums to 100%.

## Results

Rolling one-month-ahead forecasts. Train = last 12 training months (to June 2025),
Test = 16 months after June 2025. Errors are in **percentage points** of basket share,
averaged over all Region × Quality categories.

| Model | MAE train | MAE test | RMSE train | RMSE test | R² train | R² test |
|---|---|---|---|---|---|---|
| ARIMAX | 0.34 | 0.49 | 0.76 | 1.21 | 0.969 | 0.910 |
| **Random Forest** | **0.31** | **0.43** | **0.71** | 1.21 | **0.973** | 0.911 |
| XGBoost | 0.32 | 0.44 | 0.74 | **1.20** | 0.971 | **0.911** |
| ROCKET | 0.72 | 0.77 | 1.49 | 1.63 | 0.881 | 0.836 |

| ARIMAX | Random Forest |
|---|---|
| ![ARIMAX errors](figures/arimax_errors.png) | ![Random Forest errors](figures/random_forest_errors.png) |
| **XGBoost** | **ROCKET** |
| ![XGBoost errors](figures/xgboost_errors.png) | ![ROCKET errors](figures/rocket_errors.png) |

### Feature importance

Permutation importance for the Random Forest over July 2024 – June 2025: the increase in
MAE when a feature is shuffled (supply variables) or replaced by a past value (market
variables, which are identical across categories).

![Random Forest permutation feature importance](figures/rf_feature_importance.png)

| Feature | Mean MAE increase (pp) |
|---|---|
| Supply_Bbls | 0.089 |
| OtherRegionsSameQualitySupply | 0.002 |
| GlobalSameQualitySupply | 0.001 |
| WTI_Dubai_Spread | 0.001 |
| Other price variables | ≤ 0.0005 or negative |

### Interpretation

- The three tree and ARIMAX models reach a similar accuracy: about **0.4–0.5 pp mean
  absolute error** on the test period, i.e. the predicted share of a category is on
  average less than half a percentage point away from the actual share.
- **Random Forest** has the lowest MAE. XGBoost is practically equivalent. ROCKET is
  clearly weaker, which is consistent with the small number of monthly windows.
- The gap between train and test errors stays moderate, so the models are reasonably
  stable over time.
- **Regional supply is by far the most useful feature.** Prices and spreads add almost
  nothing, which confirms the near-zero correlations found in [module 2](../M2/README.md).
- The models also use the last 12 months of shares as inputs, which captures the
  persistence found in module 2. Freight, refinery margins and forward prices are
  natural next candidate features.

## Data sources

This module contains **no data**. The extraction modules (database connections, SQL
queries) and all datasets (CSV files, model outputs, executed notebooks) are kept
private and excluded via `.gitignore`.

| Source | Content | Licence |
|---|---|---|
| Kpler | Crude oil flows and supply by grade and origin | Commercial, not redistributable |
| S&P Global | Brent, WTI and Dubai benchmark prices | Commercial, not redistributable |
