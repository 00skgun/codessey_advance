"""python -m unittest -v로 A5-1의 데이터와 학습 산출물을 다시 검산한다."""

import json
import pickle
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data_gen import ROOT, FEATURES, load
from preprocess import ALPHAS, baseline, pipeline, split
from train import evaluate, ART, OUT, digest


class FinanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load()
        cls.train, cls.test = split(cls.raw)
        cls.result = json.loads((OUT / "metrics.json").read_text(encoding="utf8"))
        cls.ref = pd.read_csv(
            ART / "test_predictions.csv", index_col="row", float_precision="round_trip"
        )

    def test_split_and_targets(self):
        self.assertEqual(len(self.raw), 10000)
        self.assertEqual(self.raw.is_overdue.sum(), 1201)
        self.assertEqual((len(self.train), len(self.test)), (8000, 2000))
        self.assertEqual(self.raw.loc[self.test, "is_overdue"].sum(), 240)
        self.assertFalse(set(self.train) & set(self.test))
        self.assertEqual(len(FEATURES), 6)
        self.assertFalse(set(FEATURES) & {"is_overdue", "credit_score"})
        with np.load(ART / "split.npz") as rows:
            np.testing.assert_array_equal(self.train, rows["train"])
            np.testing.assert_array_equal(self.test, rows["test"])
        np.testing.assert_array_equal(self.ref.index, self.test)

    def test_five_rules_and_boundaries(self):
        rows = pd.DataFrame(
            {
                "age": [40] * 6,
                "annual_income": [2999, 3000, 4000, 4000, 4000, 3000],
                "spending_score": [10] * 6,
                "debt_ratio": [0, 0.69, 0.69, 0.70, 0, 0.70],
                "credit_card_count": [1] * 6,
                "overdue_count_6m": [0, 0, 2, 1, 0, 0],
            }
        )
        scores, labels = baseline(rows)
        np.testing.assert_array_equal(scores, [2, 1, 2, 2, 0, 2])
        np.testing.assert_array_equal(labels, [1, 0, 1, 1, 0, 1])

    def test_unknown_category_and_missing_value(self):
        # 범주형 입력이 없는 원 데이터와 섞지 않고 변환기만 별도 검사한다.
        dummy = pd.DataFrame({"number": [1.0, np.nan, 3.0], "category": ["a", "b", np.nan]})
        fit = pipeline(Ridge()).fit(dummy, [0.0, 0.5, 1.0])
        z = fit["prep"].transform(pd.DataFrame({"number": [np.nan], "category": ["unknown"]}))
        np.testing.assert_allclose(z, [[0, 0, 0]])

    def test_train_only_and_saved_forest(self):
        meta = json.loads((ART / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(digest(ROOT / "finance_data.csv"), meta["files"]["finance_data.csv"])
        for name in ["forest.pkl", "split.npz", "test_predictions.csv"]:
            self.assertEqual(digest(ART / name), meta["files"][name])
        with (ART / "forest.pkl").open("rb") as stream:
            fitted = pickle.load(stream)
        prep = fitted["prep"].named_transformers_["num"]
        train = self.raw.loc[self.train, FEATURES]
        self.assertEqual(prep["scale"].n_samples_seen_, 8000)
        np.testing.assert_allclose(prep["scale"].mean_, train.mean())
        np.testing.assert_allclose(prep["impute"].statistics_, train.median())
        p = fitted.predict_proba(self.raw.loc[self.test, FEATURES])[:, 1]
        np.testing.assert_allclose(p, self.ref.forest, rtol=0, atol=1e-12)
        summary = self.result["classification"]
        self.assertEqual(fitted["model"].class_weight, "balanced")
        self.assertEqual(len(summary["grid"]), 9)
        self.assertEqual(summary["best"]["f1"], max(t["f1"] for t in summary["grid"]))
        self.assertEqual(fitted["model"].max_depth, summary["best"]["depth"])
        self.assertEqual(fitted["model"].min_samples_leaf, summary["best"]["leaf"])

    def test_metrics_from_saved_scores(self):
        truth = self.raw.loc[self.test, "is_overdue"]
        for key, score, decision in [
            ("Rules", "rule_points", "rule_label"),
            ("Logistic", "logistic", "logistic_label"),
            ("Random Forest", "forest", "forest_label"),
        ]:
            actual = evaluate(truth, self.ref[score], self.ref[decision])
            self.assertEqual(actual, self.result["classification"]["metrics"][key])
        target = self.raw.loc[self.test, "credit_score"].to_numpy()
        for method in ["Ridge", "Lasso"]:
            values = self.ref[method].to_numpy()
            self.assertTrue(((values >= 0) & (values <= 1000)).all())
            info = self.result["regression"][method]
            self.assertEqual([r["alpha"] for r in info["path"]], ALPHAS)
            self.assertEqual(
                info["alpha"], min(info["path"], key=lambda r: r["cv_rmse"])["alpha"]
            )
            self.assertAlmostEqual(np.sqrt(np.mean((target - values) ** 2)), info["rmse"])
            self.assertAlmostEqual(np.mean(abs(target - values)), info["mae"])
            self.assertAlmostEqual(
                1 - np.sum((target - values) ** 2) / np.sum((target - target.mean()) ** 2),
                info["r2"],
            )


if __name__ == "__main__":
    unittest.main()
