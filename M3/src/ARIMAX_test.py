"""China crude basket - ARIMAX with sktime (CAS project).

Same Train/Test rolling evaluation periods as the Random Forest script.
Uses prepare_data.py: supply and market data are ALREADY aligned to import month.

Install: uv add sktime pmdarima scikit-learn pandas numpy matplotlib
Run:     uv run python ARIMAX_CAS_sktime.py
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sktime.forecasting.arima import ARIMA
from prepare_data import prepare_forecasting_data

# 1. SETTINGS
START = "2017-03"
END = str(pd.Timestamp.today().to_period("M") - 1)
TRAIN_END = pd.Period("2025-06", freq="M")
TRAIN_EVALUATION_MONTHS = 12
MIN_HISTORY = 24
ARIMA_ORDER = (1, 0, 0)  # ARIMAX: AR(1) + external economic variables
FEATURES = ["Supply_Bbls", "GlobalSameQualitySupply", "WTI", "Brent", "Dubai"]
GROUPS = ["Region", "CrudeQuality"]
OUTPUT = Path(__file__).resolve().parent / "arimax_sktime_outputs"
OUTPUT.mkdir(exist_ok=True)


def predict_one_series(y_history, X_history, X_next):
    """Fit a fresh sktime ARIMAX for one category; predict one month ahead."""
    # Calculate missing-value replacements using historical data only.
    medians = X_history.median().fillna(0)
    train = X_history.fillna(medians).fillna(0)
    next_month = X_next.fillna(medians).fillna(0)

    # Avoid constant predictors and scale each remaining feature.
    useful = train.columns[train.std(ddof=0) > 1e-10]
    if len(useful):
        scaler = StandardScaler()
        train = pd.DataFrame(scaler.fit_transform(train[useful]), index=train.index, columns=useful)
        next_month = pd.DataFrame(scaler.transform(next_month[useful]), index=next_month.index, columns=useful)
    else:
        train, next_month = None, None

    # Each series has its own monthly PeriodIndex, as required for forecasting.
    history_months = y_history.index.get_level_values("Month")
    target = pd.Series(y_history.to_numpy(dtype=float), index=history_months, name="BasketShare")
    if train is not None:
        train.index = history_months
        next_month.index = X_next.index.get_level_values("Month")

    model = ARIMA(order=ARIMA_ORDER, seasonal_order=(0, 0, 0, 0), suppress_warnings=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(y=target, X=train)
        forecast = model.predict(fh=[1], X=next_month)
    return float(forecast.iloc[0])


def evaluate_months(evaluation_months, label):
    """Refit using only earlier months, then forecast each category."""
    rows = []
    for month in evaluation_months:
        print(f"{label}: {month}", flush=True)
        for (region, quality), group in y.groupby(level=GROUPS):
            history = group.index.get_level_values("Month") < month
            past_y = group.loc[history]
            if len(past_y) < MIN_HISTORY:
                raise ValueError(f"Insufficient history: {region}/{quality}, {month}")
            current_index = (region, quality, month)
            try:
                prediction = predict_one_series(
                    past_y, X.loc[past_y.index], X.loc[[current_index]]
                )
            except Exception as exc:
                raise RuntimeError(f"ARIMAX failed for {current_index}: {exc}") from exc
            rows.append((region, quality, month, float(y.loc[current_index]), prediction))

    result = pd.DataFrame(
        rows, columns=[*GROUPS, "Month", "Actual", "Prediction_Raw"]
    ).set_index([*GROUPS, "Month"]).sort_index()

    # Each monthly basket must contain nonnegative shares summing to 100%.
    positive = result["Prediction_Raw"].clip(lower=0)
    if not np.isfinite(positive.to_numpy()).all():
        raise ValueError(f"{label}: non-finite predictions")
    totals = positive.groupby(level="Month").transform("sum")
    if (totals <= 0).any():
        raise ValueError(f"{label}: zero predicted basket total")
    result["Prediction"] = positive / totals
    result["Absolute_Error_pp"] = (result["Actual"] - result["Prediction"]).abs() * 100
    return result


# 2. LOAD DATA
# New Kpler pipeline is handled by prepare_data.py. Do not shift supply or prices again.
data = prepare_forecasting_data(start_date=START, end_date=END)
data = data.reorder_levels([*GROUPS, "Month"]).sort_index()
if data.index.has_duplicates:
    raise ValueError("Duplicate Region / CrudeQuality / Month")
X = data[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
y = pd.to_numeric(data["BasketShare"], errors="raise").rename("BasketShare")
months = y.index.get_level_values("Month")
if not np.allclose(y.groupby(level="Month").sum(), 1, atol=1e-6, rtol=0):
    raise ValueError("Actual monthly basket does not sum to 100%")

# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
train_months = months[months <= TRAIN_END].unique().sort_values()
test_months = months[months > TRAIN_END].unique().sort_values()
if len(train_months) < MIN_HISTORY + TRAIN_EVALUATION_MONTHS or not len(test_months):
    raise ValueError("Insufficient Train or Test months")
train_eval_months = train_months[-TRAIN_EVALUATION_MONTHS:]
print(f"Train: {train_months.min()} to {train_months.max()}")
print(f"Train evaluation: {train_eval_months.min()} to {train_eval_months.max()}")
print(f"Test: {test_months.min()} to {test_months.max()}")

# 4. ROLLING BACKTEST
# This can take time: one separate ARIMAX fit per series and forecast month.
train_results = evaluate_months(train_eval_months, "TRAIN")
test_results = evaluate_months(test_months, "TEST")

# 5. COMPARE RESULTS
summary = []
for label, result in [("Train", train_results), ("Test", test_results)]:
    actual, predicted = result["Actual"], result["Prediction"]
    summary.append({
        "Dataset": label,
        "Months": result.index.get_level_values("Month").nunique(),
        "MAE_pp": mean_absolute_error(actual, predicted) * 100,
        "RMSE_pp": np.sqrt(mean_squared_error(actual, predicted)) * 100,
        "R2": r2_score(actual, predicted),
    })
summary = pd.DataFrame(summary).set_index("Dataset")
print("\n========== SKTIME ARIMAX: TRAIN VS TEST ==========")
print(summary.round(4).to_string())
print("Train metrics are rolling forecasts, NOT in-sample fitting metrics.")
train_results.reset_index().to_csv(OUTPUT / "train_predictions.csv", index=False)
test_results.reset_index().to_csv(OUTPUT / "test_predictions.csv", index=False)
summary.to_csv(OUTPUT / "train_test_metrics.csv")

# 6. PLOT
summary[["MAE_pp", "RMSE_pp"]].plot(kind="bar", figsize=(8, 5))
plt.title("ARIMAX (sktime) - Train vs Test")
plt.ylabel("Error (percentage points)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT / "train_test_comparison.png", dpi=160)
plt.show()
