"""A5-1이 저장한 전처리와 포레스트로 동일한 시험 행의 연체 출력을 분해한다."""

import json
from hashlib import sha256
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score
from data_gen import ROOT, FEATURES, load, load_experiment, manifest

OUT = ROOT / "outputs"


def save(stem):
    plt.savefig(OUT / f"{stem}.png", dpi=145, bbox_inches="tight")
    plt.close("all")


def main():
    np.random.seed(42)
    data = load()
    spec = manifest()
    if not (OUT / "clustering.json").is_file():
        raise FileNotFoundError("먼저 python analysis_clustering.py를 실행하세요.")
    info = json.loads((OUT / "clustering.json").read_text(encoding="utf8"))
    if (
        info["source"] != spec["files"]["finance_data.csv"]
        or info["assignments"] != sha256((OUT / "assignments.csv").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "군집과 입력이 일치하지 않습니다. analysis_clustering.py를 다시 실행하세요."
        )
    groups = pd.read_csv(OUT / "assignments.csv", index_col="row").cluster
    fitted, sample, p, ref = load_experiment(data)
    test, y = sample.index, data["is_overdue"]
    # 군집용 스케일러와 분류용 스케일러의 학습 범위가 다르다.
    # SHAP에는 A5-1의 학습 전처리 결과를 전달하고 그림의 단위만 원본으로 복원한다.
    z = fitted["prep"].transform(sample)
    forest = fitted["model"]
    result = shap.TreeExplainer(forest)(z)[:, :, 1]
    exp = shap.Explanation(
        values=result.values,
        base_values=result.base_values,
        data=sample.to_numpy(),
        feature_names=FEATURES,
    )
    gap = np.max(abs(exp.base_values + exp.values.sum(1) - p))
    assert gap < 1e-7
    metrics = {
        "n": len(test),
        "base": float(exp.base_values[0]),
        "max_error": float(gap),
        "auc": float(roc_auc_score(y.loc[test], p)),
        "rate": float(y.mean()),
        "model": {
            "n_estimators": forest.n_estimators,
            "max_depth": forest.max_depth,
            "min_samples_leaf": forest.min_samples_leaf,
        },
        "a5_1_files": spec["files"],
        "prediction_max_difference": float(np.max(abs(p - ref["forest"].to_numpy()))),
        "same_labels": int(np.sum((p >= 0.5) == ref["forest_label"].to_numpy())),
    }
    detail = pd.DataFrame(exp.values, columns=FEATURES, index=test)
    detail.insert(0, "base", exp.base_values)
    detail.insert(0, "p_5_1", ref["forest"])
    detail.insert(0, "p_5_2", p)
    detail.to_csv(OUT / "shap_checks.csv", index_label="row")
    importance = pd.Series(np.abs(exp.values).mean(0), index=FEATURES).sort_values(
        ascending=False
    )
    metrics["importance"] = importance.to_dict()
    shap.plots.beeswarm(exp, show=False, plot_size=(9, 4.6))
    save("summary")
    metrics["directions"] = {}
    for name in dict.fromkeys([*importance.index[:2], "debt_ratio"]):
        term = exp[:, name]
        x = sample[name].to_numpy()
        # 연체 횟수는 0이 많아 0과 1 이상을 분리한다.
        lo, hi = (
            (x == 0, x > 0)
            if name == "overdue_count_6m"
            else (x <= np.quantile(x, 0.25), x >= np.quantile(x, 0.75))
        )
        metrics["directions"][name] = [float(term.values[m].mean()) for m in (lo, hi)]
        shap.plots.scatter(term, show=False, color="#08766e")
        save("dependence_" + name)
    metrics["cases"] = {}
    # 부채 비율이 같은 두 사례를 비교한다. 실제 정답은 선정에 쓰지 않는다.
    comparable = sample.debt_ratio.to_numpy() == 0.75
    for kind, mask, target in [("approve", p < 0.5, 0.10), ("reject", p >= 0.5, 0.85)]:
        eligible = mask & comparable
        if not eligible.any():
            raise ValueError("부채 비율 0.75 구간에 두 판정이 모두 필요합니다.")
        idx = int(np.argmin(np.where(eligible, abs(p - target), np.inf)))
        row = int(test[idx])
        metrics["cases"][kind] = dict(
            row=row,
            cluster=int(groups.loc[row]),
            probability=float(p[idx]),
            features=sample.loc[row].to_dict(),
            ridge=float(ref.at[row, "Ridge"]),
            rule_points=int(ref.at[row, "rule_points"]),
            logistic=float(ref.at[row, "logistic"]),
            actual=int(y.loc[row]),
            contributions=dict(zip(FEATURES, exp.values[idx].tolist())),
        )
        shap.plots.waterfall(exp[idx], show=False)
        save(kind)
    report = json.dumps(metrics, indent=2)
    (OUT / "report.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
