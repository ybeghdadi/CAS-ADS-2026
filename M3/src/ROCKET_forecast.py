"""ROCKET one-month-ahead rolling forecast using prepare_data.py.

Target: monthly China crude BasketShare per (Region, CrudeQuality).
Predictors: previous 12 BasketShare values and 12 observations of each
exogenous feature, ending at the target month. Exogenous inputs are already
lagged to their information-availability month by prepare_data.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prepare_data import prepare_forecasting_data

START = '2017-03'
END = str(pd.Timestamp.today().to_period('M') - 1)
TRAIN_END = pd.Period('2025-06', freq='M')
TRAIN_EVALUATION_MONTHS = 12
WINDOW = 36
FEATURES = [
    'Supply_Bbls', 'GlobalSameQualitySupply', 'OtherRegionsSameQualitySupply',
    'WTI', 'Brent', 'Dubai', 'Brent_Dubai_Spread',
    'WTI_Dubai_Spread', 'Brent_WTI_Spread',
]


def load_examples():
    data = prepare_forecasting_data(start_date=START, end_date=END)
    data = data.reorder_levels(['Region', 'CrudeQuality', 'Month']).sort_index()
    if data.index.has_duplicates:
        raise ValueError('Duplicate panel keys')
    required = FEATURES + ['BasketShare']
    missing = set(required).difference(data.columns)
    if missing:
        raise ValueError(f'Missing input columns: {sorted(missing)}')
    data = data.copy()
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors='coerce')
    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    data['BasketShare'] = pd.to_numeric(data['BasketShare'], errors='raise')
    validate_basket(data['BasketShare'], 'Full input')
    arrays, targets, keys = [], [], []
    for (region, quality), g in data.groupby(level=['Region', 'CrudeQuality'], sort=True):
        g = g.droplevel(['Region', 'CrudeQuality']).sort_index()
        periods = g.index
        x = g[FEATURES].to_numpy(dtype=float)
        y = g['BasketShare'].to_numpy(dtype=float)
        for i in range(WINDOW, len(g)):
            expected = pd.period_range(periods[i-WINDOW], periods=WINDOW+1, freq='M')
            if not periods[i-WINDOW:i+1].equals(expected):
                continue
            # 1 target-history channel and 9 exogenous channels, 12 time steps.
            # No BasketShare from the target month is included.
            channels = np.vstack((y[i-WINDOW:i][None, :], x[i-WINDOW+1:i+1].T))
            arrays.append(channels)
            targets.append(y[i])
            keys.append((region, quality, periods[i]))
    if not keys:
        raise ValueError('No valid 12-month forecasting windows')
    idx = pd.MultiIndex.from_tuples(keys, names=['Region', 'CrudeQuality', 'Month'])
    return np.stack(arrays), np.asarray(targets), idx


def validate_basket(shares, label):
    if shares.isna().any() or not np.isfinite(shares.to_numpy(dtype=float)).all():
        raise ValueError(f'{label}: non-finite shares')
    if ((shares < -1e-6) | (shares > 1 + 1e-6)).any():
        raise ValueError(f'{label}: shares outside [0,1]')
    sums = shares.groupby(level='Month').sum()
    if not np.allclose(sums, 1.0, atol=1e-6, rtol=0):
        raise ValueError(f'{label}: monthly shares do not sum to one: {sums}')


def prepare_windows(X_train, X_predict):
    """Impute and standardize channels using training windows only.

    ROCKET accepts a 3D multivariate panel (samples, channels, time steps).
    No statistics from the prediction month are used to fit preprocessing.
    """
    train, predict = X_train.copy(), X_predict.copy()
    medians = np.array([
        np.median(channel[np.isfinite(channel)])
        if np.isfinite(channel).any() else 0.0
        for channel in np.moveaxis(train, 1, 0)
    ])
    for j, median in enumerate(medians):
        train[:, j, :] = np.where(np.isfinite(train[:, j, :]), train[:, j, :], median)
        predict[:, j, :] = np.where(np.isfinite(predict[:, j, :]), predict[:, j, :], median)
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (train - mean) / std, (predict - mean) / std


def compute_metrics(frame, label):
    a, p = frame['Actual'].to_numpy(), frame['Prediction'].to_numpy()
    err = a-p
    denom = ((a-a.mean())**2).sum()
    return {'Dataset': label,
            'Months': frame.index.get_level_values('Month').nunique(),
            'MAE_pp': np.abs(err).mean()*100,
            'RMSE_pp': np.sqrt(np.mean(err**2))*100,
            'R2': 1-(err**2).sum()/denom if denom else np.nan}


def run():
    X, y, idx = load_examples()
    name = "ROCKET"
    output_dir = "rocket_train_test_outputs"
    months = idx.get_level_values('Month')
    train_months = months[months <= TRAIN_END].unique().sort_values()
    test_months = months[months > TRAIN_END].unique().sort_values()
    if len(train_months) <= TRAIN_EVALUATION_MONTHS or len(test_months) == 0:
        raise ValueError('Insufficient train/test history')
    eval_sets = [('Train', train_months[-TRAIN_EVALUATION_MONTHS:]), ('Test', test_months)]
    output = Path(__file__).resolve().parent / output_dir
    output.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for label, eval_months in eval_sets:
        frames = []
        for month in eval_months:
            train_mask = np.asarray(months < month)
            test_mask = np.asarray(months == month)
            if train_mask.sum() < 30 or not test_mask.any():
                raise ValueError(f'{label} {month}: insufficient windows')
            xtr, xte = prepare_windows(X[train_mask], X[test_mask])
            model = create_model()
            model.fit(xtr, y[train_mask])
            pred = np.asarray(model.predict(xte), dtype=float).reshape(-1)
            if len(pred) != test_mask.sum() or not np.isfinite(pred).all():
                raise ValueError(f'{label} {month}: invalid model predictions')
            positive = np.maximum(pred, 0)
            if positive.sum() <= 0:
                raise ValueError(f'{label} {month}: zero predicted basket')
            frame = pd.DataFrame({
                'Actual': y[test_mask], 'Prediction_Raw': pred,
                'Prediction': positive/positive.sum(),
            }, index=idx[test_mask])
            frames.append(frame)
            print(f'{name} | {label} {month} | train={train_mask.sum()} | groups={test_mask.sum()}', flush=True)
        result = pd.concat(frames).sort_index()
        validate_basket(result['Actual'], f'{label} actual')
        validate_basket(result['Prediction'], f'{label} prediction')
        result['Absolute_Error_pp'] = (result['Actual']-result['Prediction']).abs()*100
        result.reset_index().to_csv(output / f'basket_{label.lower()}_predictions.csv', index=False)
        all_results[label] = result
    summary = pd.DataFrame([compute_metrics(v, k) for k, v in all_results.items()]).set_index('Dataset')
    summary.to_csv(output / 'train_test_metrics.csv')
    print(f'\n=== {name} | ROLLING ONE-MONTH-AHEAD ===\n{summary.round(4).to_string()}')
    ax = summary[['MAE_pp', 'RMSE_pp']].plot(kind='bar', figsize=(8, 5))
    ax.set_title(f'{name}: train vs test forecast error')
    ax.set_ylabel('Percentage points')
    ax.tick_params(axis='x', rotation=0)
    plt.tight_layout()
    plt.savefig(output / 'train_test_comparison.png', dpi=160)
    plt.close()
    return all_results, summary


from sktime.regression.kernel_based import RocketRegressor

def create_model():
    return RocketRegressor(num_kernels=5000, random_state=42, n_jobs=-1)

if __name__ == "__main__":
    run()
