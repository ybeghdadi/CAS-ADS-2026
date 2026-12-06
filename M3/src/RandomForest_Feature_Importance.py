from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

from sktime.forecasting.compose import make_reduction

from prepare_data import prepare_forecasting_data


# ============================================================
# 1. CONFIGURATION
# ============================================================

START = "2017-03"
END = "2026-10"

VALIDATION_START = pd.Period("2024-07", freq="M")
VALIDATION_END = pd.Period("2025-06", freq="M")

N_REPEATS = 5
RANDOM_STATE = 42

FEATURES = [
    "Supply_Bbls",
    "GlobalSameQualitySupply",
    "OtherRegionsSameQualitySupply",
    "WTI",
    "Brent",
    "Dubai",
    "Brent_Dubai_Spread",
    "WTI_Dubai_Spread",
    "Brent_WTI_Spread",
]

OUTPUT = Path(__file__).resolve().parent / "feature_importance_outputs"
OUTPUT.mkdir(exist_ok=True)


# ============================================================
# 2. CREATE RANDOM FOREST MODEL
# ============================================================

def create_model():

    regressor = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ),
        RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )
    )

    model = make_reduction(
        regressor,
        window_length=12,
        strategy="recursive",
        scitype="tabular-regressor",
        pooling="global"
    )

    model.set_config(remember_data=True)

    return model


# ============================================================
# 3. LOAD DATA
# ============================================================

data = prepare_forecasting_data(
    start_date=START,
    end_date=END
)

data = data.reorder_levels(
    ["Region", "CrudeQuality", "Month"]
).sort_index()

X = data[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

y = pd.to_numeric(
    data["BasketShare"],
    errors="raise"
).rename("BasketShare")

months = y.index.get_level_values("Month")

validation_months = months[
    (months >= VALIDATION_START)
    & (months <= VALIDATION_END)
].unique().sort_values()


# ============================================================
# 4. NORMALIZE BASKET PREDICTIONS
# ============================================================

def normalize_predictions(prediction):

    prediction = prediction.clip(lower=0)

    total = prediction.sum()

    if not np.isfinite(total) or total <= 0:
        raise ValueError("Cannot normalize predictions")

    return prediction / total


# ============================================================
# 5. CALCULATE PERMUTATION IMPORTANCE
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

importance_results = []

for month in validation_months:

    print(f"\nProcessing month: {month}", flush=True)

    history = months < month
    current = months == month

    X_train = X.loc[history]
    y_train = y.loc[history]

    X_current = X.loc[current]
    y_current = y.loc[current]

    # Train on all historical observations
    model = create_model()

    model.fit(
        y=y_train.to_frame(),
        X=X_train
    )

    # Baseline prediction
    baseline_prediction = model.predict(
        fh=[1],
        X=X_current
    )

    baseline_prediction = baseline_prediction.reindex(
        y_current.index
    )["BasketShare"]

    baseline_prediction = normalize_predictions(
        baseline_prediction
    )

    baseline_mae = mean_absolute_error(
        y_current,
        baseline_prediction
    ) * 100

    print(
        f"Baseline MAE: {baseline_mae:.4f} pp",
        flush=True
    )

    # Test each explanatory variable
    for feature in FEATURES:

        for repeat in range(N_REPEATS):

            X_permuted = X_current.copy()

            # Market variables have the same value across categories
            # for a given month. Replace their values with historical
            # observations rather than shuffling categories.

            MARKET_FEATURES = [
                "WTI",
                "Brent",
                "Dubai",
                "Brent_Dubai_Spread",
                "WTI_Dubai_Spread",
                "Brent_WTI_Spread",
            ]

            if feature in MARKET_FEATURES:

                # Use only months preceding the forecast month
                historical_values = (
                    X_train[feature]
                    .dropna()
                    .unique()
                )

                if len(historical_values) < 2:
                    continue

                replacement = rng.choice(historical_values)

                X_permuted[feature] = replacement

            else:

                # Supply variables differ across regions and qualities
                X_permuted[feature] = rng.permutation(
                    X_permuted[feature].to_numpy()
                )

            permuted_prediction = model.predict(
                fh=[1],
                X=X_permuted
            )

            permuted_prediction = permuted_prediction.reindex(
                y_current.index
            )["BasketShare"]

            permuted_prediction = normalize_predictions(
                permuted_prediction
            )

            permuted_mae = mean_absolute_error(
                y_current,
                permuted_prediction
            ) * 100

            importance_results.append({
                "Month": str(month),
                "Feature": feature,
                "Repeat": repeat + 1,
                "Baseline_MAE_pp": baseline_mae,
                "Permuted_MAE_pp": permuted_mae,
                "Importance_pp": (
                    permuted_mae - baseline_mae
                )
            })


# ============================================================
# 6. AGGREGATE RESULTS
# ============================================================

results = pd.DataFrame(importance_results)

summary = (
    results
    .groupby("Feature")["Importance_pp"]
    .agg(["mean", "std"])
    .rename(columns={
        "mean": "Mean_Importance_pp",
        "std": "Std_Importance_pp"
    })
    .sort_values(
        "Mean_Importance_pp",
        ascending=False
    )
)

print("\n========== FEATURE IMPORTANCE ==========")

print(summary.round(4).to_string())


# ============================================================
# 7. EXPORT RESULTS
# ============================================================

results.to_csv(
    OUTPUT / "permutation_importance_details.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "permutation_importance_summary.csv"
)


# ============================================================
# 8. PLOT
# ============================================================

plt.figure(figsize=(11, 6))

summary["Mean_Importance_pp"].sort_values().plot(
    kind="barh"
)

plt.xlabel("Increase in MAE (percentage points)")

plt.ylabel("Feature")

plt.title(
    "Random Forest - Permutation Feature Importance"
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "feature_importance.png",
    dpi=160
)

plt.show()