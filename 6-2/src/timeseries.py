"""Chronological next-observation forecasting, with Train-only scaler fitting."""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import fit_predict_baselines, regression_metrics
from .common import ARTIFACTS, DATA, event, save_json, setup

WINDOW = 20


def split_boundaries(n):
    return int(n * .7), int(n * .8)


def make_windows(values, scaler, mode, window=WINDOW):
    """X[t] = values[t-window:t], never values[t] or any later observation."""
    if mode == 'level':
        transformed = scaler.transform(values.reshape(-1, 1)).ravel()
        first = window
    else:
        changes = np.r_[np.nan, np.diff(values)]
        transformed = scaler.transform(changes.reshape(-1, 1)).ravel()
        first = window + 1
    targets = np.arange(first, len(values))
    x = np.stack([transformed[t - window:t] for t in targets]).astype('float32')
    y = transformed[targets].astype('float32')
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x[:, :, None], y[:, None], targets


class ForecastLSTM(nn.Module):
    def __init__(self, mode):
        super().__init__()
        hidden = 32 if mode == 'level' else 16
        self.rnn = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2 if mode == 'delta' else 0), nn.Linear(hidden, 1))

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1])


def train_model(values, dates, train_end, validation_end, mode, epochs=50):
    setup()
    name = 'LSTM_level' if mode == 'level' else 'LSTM_delta'
    # Fit is explicitly limited to Train. Validation and Test get transform only.
    fit_values = values[:train_end] if mode == 'level' else np.diff(values[:train_end])
    scaler = StandardScaler().fit(fit_values.reshape(-1, 1))
    x, y, targets = make_windows(values, scaler, mode)
    masks = {'Train': targets < train_end,
             'Validation': (targets >= train_end) & (targets < validation_end),
             'Test': targets >= validation_end}
    tensors = {split: (torch.from_numpy(x[mask]), torch.from_numpy(y[mask]))
               for split, mask in masks.items()}
    # No shuffle, including within Train, to make the chronological policy explicit.
    loader = DataLoader(TensorDataset(*tensors['Train']), batch_size=64, shuffle=False)
    model = ForecastLSTM(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001,
                                 weight_decay=.01 if mode == 'delta' else 0)
    criterion = nn.MSELoss()
    best, best_epoch, best_state, stale = float('inf'), 0, None, 0
    history = []
    start = time.perf_counter()
    event('timeseries_training_started', model=name)
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses = {split: float(criterion(model(tensors[split][0]), tensors[split][1]))
                      for split in ('Train', 'Validation')}
        history.append({'epoch': epoch, **{f'{s}_loss': v for s, v in losses.items()}})
        if losses['Validation'] < best - 1e-7:
            best, best_epoch = losses['Validation'], epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        print(name, epoch, losses, flush=True)
        if stale >= 10:
            break
    model.load_state_dict(best_state)
    torch.save(best_state, ARTIFACTS / 'checkpoints' / f'{name}.pt')
    pd.DataFrame(history).to_csv(ARTIFACTS / 'metrics' / f'{name}_history.csv', index=False)
    metrics, predictions = [], []
    model.eval()
    with torch.no_grad():
        for split in ('Train', 'Validation', 'Test'):
            selected = targets[masks[split]]
            raw = model(tensors[split][0]).numpy()
            predicted = scaler.inverse_transform(raw).ravel()
            if mode == 'delta':
                predicted += values[selected - 1]  # only last observed value at prediction time
            scores = regression_metrics(values[selected], predicted)
            metrics.append({'model': name, 'split': split, **scores})
            predictions.append(pd.DataFrame({'model': name, 'split': split,
                'date': dates.iloc[selected].to_numpy(), 'target_index': selected,
                'input_end_index': selected - 1, 'actual': values[selected],
                # Preserve the exact float32 predictions when pandas writes CSV.
                'prediction': predicted.astype(np.float64)}))
    save_json(ARTIFACTS / 'metrics' / f'{name}_metadata.json', {
        'mode': mode, 'window': WINDOW, 'best_epoch': best_epoch,
        'epochs_run': len(history), 'seconds': time.perf_counter() - start,
        'scaler_fit_end_exclusive': train_end, 'scaler_n_samples': int(scaler.n_samples_seen_),
        'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
        'scaler_fit_last_date': dates.iloc[train_end - 1], 'selection': 'minimum Validation MSE',
        'stateful': False, 'test_used_for_selection': False})
    return metrics, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['initial', 'improved'], default='initial')
    args = parser.parse_args()
    setup()
    data = pd.read_csv(DATA / 'exchange_rate.csv')
    values = data.value.to_numpy(dtype=float)
    train_end, validation_end = split_boundaries(len(values))
    segments = {'Train': (0, train_end), 'Validation': (train_end, validation_end),
                'Test': (validation_end, len(values))}
    save_json(DATA / 'series_split.json', {split: {'start_index': a, 'end_index_exclusive': b,
        'count': b - a, 'first_date': data.date.iloc[a], 'last_date': data.date.iloc[b - 1]}
        for split, (a, b) in segments.items()})
    if args.stage == 'initial':
        # Baselines MUST finish evaluation and persist scores before any LSTM fitting.
        predictions = fit_predict_baselines(values, train_end)
        rows, frames = [], []
        for name, predicted in predictions.items():
            for split, (a, b) in segments.items():
                a = max(WINDOW + 1, a)
                rows.append({'model': name, 'split': split,
                             **regression_metrics(values[a:b], predicted[a:b])})
                frames.append(pd.DataFrame({'model': name, 'split': split,
                    'date': data.date.iloc[a:b], 'target_index': np.arange(a, b),
                    'input_end_index': np.arange(a, b) - 1,
                    'actual': values[a:b], 'prediction': predicted[a:b]}))
        pd.DataFrame(rows).to_csv(ARTIFACTS / 'metrics' / 'baseline_metrics.csv', index=False)
        pd.concat(frames).to_csv(ARTIFACTS / 'predictions' / 'baselines.csv', index=False)
        event('baselines_measured_before_lstm', models=list(predictions))
        mode = 'level'
    else:
        assert (ARTIFACTS / 'metrics' / 'LSTM_level_history.csv').exists()
        mode = 'delta'
    metrics, predictions = train_model(values, data.date, train_end, validation_end, mode)
    name = 'LSTM_' + mode
    pd.DataFrame(metrics).to_csv(ARTIFACTS / 'metrics' / f'{name}_metrics.csv', index=False)
    predictions.to_csv(ARTIFACTS / 'predictions' / f'{name}.csv', index=False)
    event('timeseries_training_finished', model=name)


if __name__ == '__main__':
    main()
