"""Meaningful checks for leakage, fair comparison and reproducible metrics."""
import json
import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.baselines import causal_features, regression_metrics
from src.common import ARTIFACTS, DATA
from src.timeseries import make_windows, split_boundaries


class LeakageTests(unittest.TestCase):
    def test_future_values_cannot_change_past_features(self):
        before = np.arange(100, dtype=float)
        after = before.copy()
        after[60:] = 999999
        a, b = causal_features(before), causal_features(after)
        np.testing.assert_allclose(a.iloc[:61], b.iloc[:61], equal_nan=True)

    def test_window_ends_before_target(self):
        values = np.arange(100, dtype=float)
        scaler = StandardScaler().fit(values[:70, None])
        for mode in ['level', 'delta']:
            x, y, indices = make_windows(values, scaler, mode)
            changed = values.copy()
            changed[80:] += 10000
            x2, _, _ = make_windows(changed, scaler, mode)
            np.testing.assert_allclose(x[indices <= 80], x2[indices <= 80])
            self.assertEqual(x.shape[1], 20)

    def test_images_have_no_id_or_exact_pixel_overlap(self):
        manifest = pd.read_csv(DATA / 'image_manifest.csv')
        self.assertTrue(manifest.sample_id.is_unique)
        self.assertTrue(manifest.pixel_sha256.is_unique)
        self.assertTrue((manifest.query("split == 'Train'").groupby('label').size() == 40).all())

    def test_scaler_fits_only_train(self):
        values = pd.read_csv(DATA / 'exchange_rate.csv').value.to_numpy()
        train_end, _ = split_boundaries(len(values))
        for mode in ['level', 'delta']:
            meta = json.loads((ARTIFACTS / 'metrics' / f'LSTM_{mode}_metadata.json').read_text())
            fit = values[:train_end] if mode == 'level' else np.diff(values[:train_end])
            self.assertEqual(meta['scaler_n_samples'], len(fit))
            np.testing.assert_allclose(meta['scaler_mean'], [fit.mean()])
            np.testing.assert_allclose(meta['scaler_scale'], [fit.std()])

    def test_identical_test_dates_and_metrics(self):
        paths = [ARTIFACTS / 'predictions' / p for p in
                 ['baselines.csv', 'LSTM_level.csv', 'LSTM_delta.csv']]
        combined = pd.concat([pd.read_csv(p) for p in paths])
        expected = None
        metrics = pd.concat([pd.read_csv(ARTIFACTS / 'metrics' / name) for name in
            ['baseline_metrics.csv', 'LSTM_level_metrics.csv', 'LSTM_delta_metrics.csv']])
        metrics = metrics.query("split == 'Test'").set_index('model')
        for model, group in combined.query("split == 'Test'").groupby('model'):
            dates = group.date.tolist()
            if expected is None:
                expected = dates
            self.assertEqual(dates, expected)
            self.assertTrue((group.input_end_index < group.target_index).all())
            calculated = regression_metrics(group.actual, group.prediction)
            for key, value in calculated.items():
                self.assertAlmostEqual(value, metrics.loc[model, key], places=7)

    def test_probe_really_freezes_backbone_and_batchnorm(self):
        original = torch.load(DATA / 'cache' / 'torch' / 'checkpoints' / 'resnet18-f37072fd.pth', weights_only=True)
        probe = torch.load(ARTIFACTS / 'checkpoints' / 'linear_probe.pt', weights_only=True)
        for name, value in original.items():
            if not name.startswith('fc.'):
                self.assertTrue(torch.equal(value, probe[name]), name)
        tuned = torch.load(ARTIFACTS / 'checkpoints' / 'finetune.pt', weights_only=True)
        for key in ['conv1.weight', 'layer1.0.conv1.weight', 'layer4.1.conv2.weight']:
            self.assertFalse(torch.equal(tuned[key], probe[key]), key)

    def test_image_metrics_match_saved_predictions(self):
        for model in ['scratch', 'linear_probe', 'finetune', 'finetune_regularized']:
            frame = pd.read_csv(ARTIFACTS / 'predictions' / f'{model}_Test.csv')
            scores = pd.read_csv(ARTIFACTS / 'metrics' / f'{model}_metrics.csv').set_index('split')
            self.assertAlmostEqual(float(frame.correct.mean()), scores.loc['Test', 'accuracy'], places=8)
            p = frame[[f'prob_{i}' for i in range(5)]].to_numpy()
            loss = -np.log(p[np.arange(len(frame)), frame.label]).mean()
            self.assertAlmostEqual(float(loss), scores.loc['Test', 'loss'], places=5)

    def test_baselines_are_measured_before_neural_training(self):
        events = [json.loads(line) for line in (ARTIFACTS / 'logs' / 'events.jsonl').read_text().splitlines()]
        names = [item['event'] for item in events]
        self.assertLess(names.index('baselines_measured_before_lstm'), names.index('timeseries_training_started'))
        self.assertLess(names.index('ai_visual_review_completed'),
                        next(i for i, e in enumerate(events) if e['event'] == 'image_training_started'
                             and e['model'] == 'finetune_regularized'))

    def test_review_is_real_and_honestly_attributed(self):
        rows = pd.read_csv(ARTIFACTS / 'error_analysis' / 'error_analysis.csv')
        self.assertGreaterEqual(len(rows), 30)
        self.assertTrue((rows.label != rows.prediction).all())
        self.assertTrue(rows.sample_id.is_unique)
        self.assertTrue(rows.failure_tag.notna().all())
        original = pd.read_csv(ARTIFACTS / 'predictions' / 'linear_probe_Validation.csv').set_index('sample_id')
        for row in rows.itertuples():
            self.assertEqual(row.label, original.loc[row.sample_id, 'label'])
            self.assertEqual(row.prediction, original.loc[row.sample_id, 'prediction'])
        for row in rows.itertuples():
            self.assertTrue((ARTIFACTS / 'error_analysis' / row.image_path).exists())
            if row.human_reviewed:
                self.assertTrue(isinstance(row.human_reviewer, str) and bool(row.human_reviewer.strip()))


if __name__ == '__main__':
    unittest.main()
