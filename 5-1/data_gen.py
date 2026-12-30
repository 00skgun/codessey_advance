"""코디세이 A5-1 명세의 생성 순서, 시드, 노이즈 및 불균형을 유지한다."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]


def generate():
    """두 타깃을 포함한 원본 1만 행을 만든다."""
    np.random.seed(42)
    n = 10000
    df = pd.DataFrame(
        {
            "age": np.random.randint(20, 70, n),
            "annual_income": np.random.normal(5000, 2000, n).round(0),
            "spending_score": np.random.randint(1, 100, n),
            "debt_ratio": np.random.uniform(0, 1, n).round(2),
            "credit_card_count": np.random.randint(1, 10, n),
            "overdue_count_6m": np.random.poisson(0.5, n),
        }
    )
    df["annual_income"] = df.annual_income.clip(lower=1500)
    df["credit_score"] = (
        (
            300
            + df.annual_income / 100 * 3
            - df.overdue_count_6m * 50
            - df.debt_ratio * 100
            + np.random.normal(0, 30, n)
        )
        .clip(0, 1000)
        .round(0)
    )
    low = df.credit_score < df.credit_score.quantile(0.15)
    df["is_overdue"] = np.where(low & (np.random.rand(n) > 0.2), 1, 0)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def load():
    """다른 CSV가 있을 때 덮어쓰기나 결합을 방지한다."""
    path = ROOT / "finance_data.csv"
    expected = generate()
    if not path.exists():
        expected.to_csv(path, index=False)
    frame = pd.read_csv(path)
    pd.testing.assert_frame_equal(frame, expected, check_exact=True, check_dtype=False)
    return frame


if __name__ == "__main__":
    df = load()
    print(len(df), df.is_overdue.mean())
