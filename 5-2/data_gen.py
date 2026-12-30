"""이전 파일명을 유지한 A5-1 입력 검증기. 이 폴더에서는 데이터를 생성하지 않는다."""

from hashlib import sha256
import json
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "5-1"
ART = SOURCE / "artifacts"
FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]


def manifest():
    """5-1 학습이 끝나서 네 파일이 한 세트로 준비됐는지 검사한다."""
    path = ART / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("먼저 5-1 폴더에서 python train.py를 실행하세요.")
    spec = json.loads(path.read_text(encoding="utf8"))
    if (
        spec["features"] != FEATURES
        or spec["seed"] != 42
        or spec["sklearn"] != sklearn.__version__
    ):
        raise ValueError(
            "입력 열, 난수 시드 또는 scikit-learn 버전이 다릅니다. 5-1을 다시 실행하세요."
        )
    return spec


def checked(path, spec):
    """같은 실험으로부터 나온 결과인지 파일 단위로 확인한다."""
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != spec["files"][path.name]:
        raise ValueError(
            f"5-1의 {path.name} 파일이 없거나 바뀌었습니다. 5-1을 다시 실행하세요."
        )
    return path


def load():
    """행 순서와 여섯 입력을 5-1 원본 그대로 읽는다."""
    frame = pd.read_csv(checked(SOURCE / "finance_data.csv", manifest()))
    if list(frame.columns) != FEATURES + ["credit_score", "is_overdue"] or len(frame) != 10000:
        raise ValueError("A5-1 입력 구조가 다릅니다.")
    return frame


def load_experiment(data):
    """이미 적합된 파이프라인과 반드시 동일한 순서의 시험 입력을 돌려준다."""
    spec = manifest()
    with np.load(checked(ART / "split.npz", spec), allow_pickle=False) as split:
        train, test = split["train"], split["test"]
    if (
        len(train) != 8000
        or len(test) != 2000
        or not np.array_equal(np.sort(np.r_[train, test]), np.arange(len(data)))
    ):
        raise ValueError("분할에 중복 또는 누락이 있습니다.")
    ref = pd.read_csv(
        checked(ART / "test_predictions.csv", spec),
        index_col="row",
        float_precision="round_trip",
    )
    if not np.array_equal(ref.index.to_numpy(), test):
        raise ValueError("시험 행 순서가 다릅니다.")
    # 직접 실행한 A5-1이 저장한 로컬 모델만 사용한다. 외부 pickle은 열지 않는다.
    with checked(ART / "forest.pkl", spec).open("rb") as stream:
        fitted = pickle.load(stream)
    if list(fitted["prep"].get_feature_names_out()) != FEATURES or list(fitted.classes_) != [
        0,
        1,
    ]:
        raise ValueError("학습 모델 입력이나 출력 순서가 다릅니다.")
    sample = data.loc[test, FEATURES]
    probabilities = fitted.predict_proba(sample)[:, 1]
    np.testing.assert_allclose(probabilities, ref["forest"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(probabilities >= 0.5, ref["forest_label"])
    return fitted, sample, probabilities, ref


if __name__ == "__main__":
    data = load()
    _, sample, _, _ = load_experiment(data)
    print(f"A5-1 CSV {len(data):,}행, 시험 예측 {len(sample):,}건 일치")
