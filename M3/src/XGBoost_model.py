"""China crude basket - XGBoost train/test forecasting (CAS project).

Run alongside prepare_data.py. Train and test are both evaluated using
one-month-ahead rolling forecasts (not in-sample fitted predictions).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sktime.forecasting.compose import make_reduction

from prepare_data import prepare_forecasting_data

# Course notebook: 3_ML_SL_TreesForests.ipynb uses XGBoost classification.
# Here we use XGBRegressor because BasketShare is continuous (regression).

# 1. SETTINGS
TRAIN_END = pd.Period("2025-06", freq="M")
START = "2017-03"
END = str(pd.Timestamp.today().to_period("M") - 1)
TRAIN_EVALUATION_MONTHS = 12  # Evaluate the final 12 months of Train
FEATURES = [
    "Supply_Bbls", "GlobalSameQualitySupply", "OtherRegionsSameQualitySupply",
    "WTI", "Brent", "Dubai", "Brent_Dubai_Spread",
    "WTI_Dubai_Spread", "Brent_WTI_Spread",
]
OUTPUT = Path(__file__).resolve().parent / "xgboost_train_test_outputs"
OUTPUT.mkdir(exist_ok=True)

# Install: uv add xgboost sktime scikit-learn pandas numpy matplotlib
# Run: uv run python XGBoost_CAS_train_test.py


def create_model():
    """Build a new global XGBoost forecasting model."""
    regressor = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.1,
            objective="reg:squarederror", random_state=42,
            n_jobs=-1, tree_method="hist",
        ),
    )
    model = make_reduction(
        regressor, window_length=12, strategy="recursive",
        scitype="tabular-regressor", pooling="global",
    )
    model.set_config(remember_data=True)
    return model


def check_basket(shares, label):
    """Check that each monthly basket adds up to 100%."""
    if shares.isna().any() or not np.isfinite(shares.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: invalid shares")
    if ((shares < -1e-6) | (shares > 1 + 1e-6)).any():
        raise ValueError(f"{label}: shares outside [0, 1]")
    totals = shares.groupby(level="Month").sum()
    if not np.allclose(totals, 1, atol=1e-6, rtol=0):
        raise ValueError(f"{label}: monthly basket does not sum to 100%:\n{totals}")


def evaluate_months(evaluation_months, label):
    """Refit on earlier months and predict each evaluation month once."""
    results = []
    for month in evaluation_months:
        print(f"{label}: {month}")
        history = months < month
        current = months == month

        print("1. Creating model", flush=True)
        model = create_model()
        print("2. Starting FIT", flush=True)
        model.fit(y=y.loc[history].to_frame(), X=X.loc[history])
        prediction = model.predict(fh=[1], X=X.loc[current])
        prediction = prediction.reindex(y.loc[current].index)["BasketShare"]
        if prediction.isna().any():
            raise ValueError(f"Missing predictions for {month}")

        results.append(pd.DataFrame({
            "Actual": y.loc[current], "Prediction_Raw": prediction,
        }))

    result = pd.concat(results).sort_index()
    positive = result["Prediction_Raw"].clip(lower=0)
    if not np.isfinite(positive.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: invalid predictions")
    totals = positive.groupby(level="Month").transform("sum")
    if (totals <= 0).any():
        raise ValueError(f"{label}: cannot normalize zero-total basket")
    result["Prediction"] = positive / totals
    result["Absolute_Error_pp"] = (
        result["Actual"] - result["Prediction"]
    ).abs() * 100
    check_basket(result["Actual"], f"{label} actual")
    check_basket(result["Prediction"], f"{label} prediction")
    return result


# 2. LOAD DATA
# Supply and market variables are already aligned by prepare_data.py.
data = prepare_forecasting_data(start_date=START, end_date=END)
data = data.reorder_levels(["Region", "CrudeQuality", "Month"]).sort_index()
if data.index.has_duplicates:
    raise ValueError("Duplicate Region / CrudeQuality / Month rows")
X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
y = pd.to_numeric(data["BasketShare"], errors="raise").rename("BasketShare")
check_basket(y, "Full dataset")
months = y.index.get_level_values("Month")

# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
train_months = months[months <= TRAIN_END].unique().sort_values()
test_months = months[months > TRAIN_END].unique().sort_values()
if len(train_months) < 25 or len(test_months) == 0:
    raise ValueError("Not enough Train or Test months")

# Evaluate the last 12 Train months; earlier Train months provide history.
train_eval_months = train_months[-TRAIN_EVALUATION_MONTHS:]
print(f"Train period: {train_months.min()} to {train_months.max()}")
print(f"Train evaluation: {train_eval_months.min()} to {train_eval_months.max()}")
print(f"Test period: {test_months.min()} to {test_months.max()}")

# 4. EVALUATE TRAIN AND TEST USING THE SAME ROLLING METHOD
# Each prediction uses only data from months before the forecast month.
train_results = evaluate_months(train_eval_months, "TRAIN")
test_results = evaluate_months(test_months, "TEST")

# 5. COMPARE RESULTS
summary = []
for label, result in [("Train", train_results), ("Test", test_results)]:
    actual = result["Actual"]
    predicted = result["Prediction"]
    summary.append({
        "Dataset": label,
        "Months": result.index.get_level_values("Month").nunique(),
        "MAE_pp": mean_absolute_error(actual, predicted) * 100,
        "RMSE_pp": np.sqrt(mean_squared_error(actual, predicted)) * 100,
        "R2": r2_score(actual, predicted),
    })

summary = pd.DataFrame(summary).set_index("Dataset")
print("\n========== TRAIN VS TEST (ROLLING FORECAST) ==========")
print(summary.round(4).to_string())
print("\nNote: Train uses rolling one-month-ahead forecasts, NOT in-sample fit.")
print("A Train/Test gap here measures forecast stability, not pure fitting error.")

train_results.reset_index().to_csv(OUTPUT / "basket_train_predictions.csv", index=False)
test_results.reset_index().to_csv(OUTPUT / "basket_test_predictions.csv", index=False)
summary.to_csv(OUTPUT / "train_test_metrics.csv")

# 6. PLOT TRAIN VS TEST ERRORS
summary[["MAE_pp", "RMSE_pp"]].plot(kind="bar", figsize=(8, 5))
plt.title("XGBoost - Train vs Test rolling forecast errors")
plt.ylabel("Error (percentage points)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT / "train_test_comparison.png", dpi=160)
plt.show()
