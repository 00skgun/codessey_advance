"""회귀 테스트. 두 실험이 같은 시험 행과 출력을 사용했는지 검산한다."""

import json
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from data_gen import ROOT, SOURCE, FEATURES, load, load_experiment, checked, manifest

OUT = ROOT / "outputs"


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((OUT / "report.json").read_text(encoding="utf8"))
        cls.frame = load()
        cls.scores = pd.read_csv(
            OUT / "shap_checks.csv", index_col="row", float_precision="round_trip"
        )
        cls.groups = pd.read_csv(OUT / "assignments.csv", index_col="row").cluster

    def test_pretrained_model(self):
        with patch.object(
            RandomForestClassifier, "fit", side_effect=AssertionError("재학습 발생")
        ):
            _, sample, p, ref = load_experiment(self.frame)
        np.testing.assert_array_equal(self.scores.index, sample.index)
        self.assertEqual(len(sample), 2000)
        self.assertEqual(self.report["a5_1_files"], manifest()["files"])
        np.testing.assert_allclose(p, self.scores.p_5_2, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ref.forest, self.scores.p_5_1, atol=1e-12, rtol=0)
        self.assertEqual(self.report["same_labels"], 2000)
        metrics = json.loads((SOURCE / "outputs/metrics.json").read_text(encoding="utf8"))
        self.assertAlmostEqual(
            self.report["auc"], metrics["classification"]["metrics"]["Random Forest"]["auc"]
        )

    def test_corrupt_input_rejected(self):
        spec = manifest()
        spec["files"]["finance_data.csv"] = "wrong"
        with self.assertRaises(ValueError):
            checked(SOURCE / "finance_data.csv", spec)

    def test_all_contributions(self):
        s = self.scores
        np.testing.assert_allclose(s.base + s[FEATURES].sum(axis=1), s.p_5_1, atol=1e-7, rtol=0)
        for key, expected in self.report["importance"].items():
            self.assertAlmostEqual(s[key].abs().mean(), expected)
        for label, case in self.report["cases"].items():
            row = case["row"]
            self.assertEqual(case["cluster"], self.groups.loc[row])
            self.assertEqual(case["actual"], self.frame.loc[row, "is_overdue"])
            self.assertEqual(case["features"]["debt_ratio"], 0.75)
            self.assertEqual(case["probability"] < 0.5, label == "approve")
            self.assertAlmostEqual(case["probability"], s.loc[row, "p_5_1"])
            self.assertAlmostEqual(
                sum(case["contributions"].values()) + self.report["base"], case["probability"]
            )

    def test_clusters(self):
        metrics = pd.read_csv(OUT / "k_scan.csv")
        self.assertEqual(len(self.groups), len(self.frame))
        self.assertEqual(self.groups.nunique(), metrics.loc[metrics.silhouette.idxmax(), "k"])
        actual = self.frame[FEATURES].groupby(self.groups).mean()
        persisted = pd.read_csv(OUT / "profiles.csv", index_col="cluster")
        np.testing.assert_allclose(actual, persisted[FEATURES])
        self.assertEqual(len(persisted.columns), len(FEATURES) + 1)


if __name__ == "__main__":
    unittest.main()
