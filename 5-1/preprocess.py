"""학습용 분할, 전처리 파이프라인과 수작업 기준 모델."""

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_gen import FEATURES

SEED = 42
ALPHAS = [0.01, 0.1, 1, 10, 100]


def split(frame):
    """점수와 연체 분류에 동일한 학습 · 시험 행을 사용한다."""
    return train_test_split(
        frame.index.to_numpy(), test_size=0.2, stratify=frame["is_overdue"], random_state=SEED
    )


def pipeline(model):
    """각 교차 검증 폴드 안에서 대치와 변환을 새로 학습한다."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    # 제공된 6개 열은 모두 수치형이다. 범주형 열이 있을 때만 이 경로를 쓴다.
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include=np.number)),
            ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", prep), ("model", model)])


def rule_score(row):
    """가상 자료용 5개 규칙. 점수가 2 이상이면 연체로 분류한다."""
    points = 0
    if row.annual_income < 3000:
        points += 2
    elif row.annual_income < 4000:
        points += 1
    if row.overdue_count_6m >= 2:
        points += 2
    elif row.overdue_count_6m == 1:
        points += 1
    if row.debt_ratio >= 0.70:
        points += 1
    return points


def baseline(X):
    """점수는 ROC 순위에, 이진 판정은 혼동 행렬에 사용한다."""
    scores = np.array([rule_score(row) for row in X[FEATURES].itertuples(index=False)])
    return scores, (scores >= 2).astype(int)
