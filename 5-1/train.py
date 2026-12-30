"""가상 고객 데이터의 회귀·분류 실험과 A5-2에 전달할 모델을 만든다."""

from hashlib import sha256
import json
import pickle
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

import charts
from data_gen import load, FEATURES, ROOT
from preprocess import split, pipeline, baseline, ALPHAS, SEED

OUT, ART = ROOT / "outputs", ROOT / "artifacts"


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def regression(X, y, train, test, pred):
    """각 모델에서 검증 RMSE로 alpha를 고른 뒤 시험 정답을 한 번 비교한다."""
    results = {}
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, model in [("Ridge", Ridge), ("Lasso", Lasso)]:
        search = GridSearchCV(
            pipeline(model()),
            {"model__alpha": ALPHAS},
            cv=folds,
            scoring="neg_root_mean_squared_error",
            error_score="raise",
        )
        search.fit(X.loc[train], y.loc[train])
        path = []
        for alpha, cv in zip(ALPHAS, search.cv_results_["mean_test_score"]):
            fit = pipeline(model(alpha=alpha)).fit(X.loc[train], y.loc[train])
            path.append(
                dict(
                    alpha=alpha,
                    cv_rmse=float(-cv),
                    coef=dict(zip(FEATURES, fit["model"].coef_.tolist())),
                )
            )
        values = np.clip(search.predict(X.loc[test]), 0, 1000)
        pred[name] = values
        truth = y.loc[test]
        results[name] = dict(
            alpha=search.best_params_["model__alpha"],
            cv_rmse=-search.best_score_,
            rmse=float(np.sqrt(mean_squared_error(truth, values))),
            mae=mean_absolute_error(truth, values),
            r2=r2_score(truth, values),
            path=path,
        )
    charts.coefficient_paths(results)
    return results


def evaluate(y, scores, labels):
    """연체 1을 양성으로 평가한다. AUC는 반올림하기 전의 점수를 쓴다."""
    return dict(
        accuracy=accuracy_score(y, labels),
        precision=precision_score(y, labels, zero_division=0),
        recall=recall_score(y, labels, zero_division=0),
        f1=f1_score(y, labels, zero_division=0),
        auc=roc_auc_score(y, scores),
        confusion=confusion_matrix(y, labels, labels=[0, 1]).tolist(),
    )


def classification(X, y, train, test, pred):
    """같은 입력·분할에서 규칙, 가중 로지스틱 회귀와 랜덤 포레스트를 비교한다."""
    Xt, yt = X.loc[train], y.loc[train]
    Xv, yv = X.loc[test], y.loc[test]
    rules, labels = baseline(Xv)
    pred["rule_points"] = rules
    pred["rule_label"] = labels
    metrics = {"Rules": evaluate(yv, rules, labels)}
    curves = {"Rules": rules}
    logistic = pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
    )
    logistic.fit(Xt, yt)
    # 3×3개 조합, 학습 세트 안에서만 5분할. 1개 스레드로 트리 합산 순서도 고정한다.
    forest = RandomForestClassifier(
        n_estimators=120, random_state=SEED, n_jobs=1, class_weight="balanced"
    )
    grid = {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [2, 8, 20]}
    search = GridSearchCV(
        pipeline(forest),
        grid,
        scoring={"f1": "f1", "auc": "roc_auc"},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        refit="f1",
        error_score="raise",
        n_jobs=1,
    )
    search.fit(Xt, yt)
    best = search.best_estimator_
    for name, model, col in [
        ("Logistic", logistic, "logistic"),
        ("Random Forest", best, "forest"),
    ]:
        scores = model.predict_proba(Xv)[:, 1]
        pred[col] = scores
        pred[col + "_label"] = (scores >= 0.5).astype(int)
        metrics[name] = evaluate(yv, scores, pred[col + "_label"])
        curves[name] = scores
    weights = best["model"].feature_importances_
    charts.classification(yv, curves, metrics, weights)
    results = search.cv_results_
    cv = [
        dict(
            depth=params["model__max_depth"],
            leaf=params["model__min_samples_leaf"],
            f1=results["mean_test_f1"][j],
            sd_f1=results["std_test_f1"][j],
            auc=results["mean_test_auc"][j],
            rank=int(results["rank_test_f1"][j]),
        )
        for j, params in enumerate(results["params"])
    ]
    return best, dict(
        metrics=metrics,
        best=cv[search.best_index_],
        grid=cv,
        n_estimators=forest.n_estimators,
        importance=dict(zip(FEATURES, weights.tolist())),
    )


def main():
    OUT.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    data = load()
    X, y = data[FEATURES], data["is_overdue"]
    train, test = split(data)
    predictions = pd.DataFrame(index=pd.Index(test, name="row"))
    reg = regression(X, data.credit_score, train, test, predictions)
    best, clf = classification(X, y, train, test, predictions)
    assert list(best["prep"].get_feature_names_out()) == FEATURES
    assert best["prep"].named_transformers_["num"]["scale"].n_samples_seen_ == len(train)
    assert predictions.notnull().all().all() and len(test) == 2000 and len(train) == 8000
    # 보고서와 다음 과제에 동일한 시험 순서와 반올림 전 점수를 넘긴다.
    predictions.to_csv(ART / "test_predictions.csv", index=True)
    np.savez_compressed(ART / "split.npz", train=train, test=test)
    with (ART / "forest.pkl").open("wb") as f:
        pickle.dump(best, f, protocol=5)
    inputs = [
        ROOT / "finance_data.csv",
        ART / "split.npz",
        ART / "test_predictions.csv",
        ART / "forest.pkl",
    ]
    manifest = dict(
        features=FEATURES,
        seed=SEED,
        sklearn=sklearn.__version__,
        files={p.name: digest(p) for p in inputs},
    )
    save_json(ART / "manifest.json", manifest)
    summary = dict(
        seed=SEED,
        features=FEATURES,
        rows=len(data),
        positive=int(y.sum()),
        train=len(train),
        train_positive=int(y.loc[train].sum()),
        test=len(test),
        test_positive=int(y.loc[test].sum()),
        regression=reg,
        classification=clf,
    )
    save_json(OUT / "metrics.json", summary)
    print("Test", len(test), "positives", int(y.loc[test].sum()))
    for name, r in reg.items():
        print(name, {k: v for k, v in r.items() if k != "path"})
    print(json.dumps(clf, indent=2))


if __name__ == "__main__":
    main()
