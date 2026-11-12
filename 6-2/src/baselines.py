"""Baselines are independent of neural-network training for a fair comparison."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def causal_features(values, window=20):
    """Row t only uses observations strictly before t; compute before splitting."""
    series = pd.Series(np.asarray(values, dtype=float))
    features = pd.DataFrame({f'lag_{lag}': series.shift(lag)
                             for lag in range(1, window + 1)})
    features['sma_5'] = series.shift(1).rolling(5).mean()
    features['ema_03'] = series.shift(1).ewm(alpha=0.3, adjust=False).mean()
    return features


def fit_predict_baselines(values, train_end, window=20):
    features = causal_features(values, window)
    lag_cols = [f'lag_{lag}' for lag in range(1, window + 1)]
    regression = LinearRegression()
    regression.fit(features.iloc[window:train_end][lag_cols], values[window:train_end])
    linear = np.full(len(values), np.nan)
    linear[window:] = regression.predict(features.iloc[window:][lag_cols])
    return {'Naive': features.lag_1.to_numpy(), 'SMA_5': features.sma_5.to_numpy(),
            'EMA_03': features.ema_03.to_numpy(), 'Linear_lag20': linear}


def regression_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    assert actual.shape == predicted.shape
    assert np.isfinite(actual).all() and np.isfinite(predicted).all()
    error = actual - predicted
    return {'MAE': float(np.abs(error).mean()),
            'RMSE': float(np.sqrt(np.square(error).mean())),
            'MAPE_pct': float((np.abs(error) / np.maximum(np.abs(actual), 1e-8)).mean() * 100)}
