"""실험을 재현하고 허용 오차를 검사한다."""

import json
from pathlib import Path
import numpy as np
from src import linear_algebra as la, calculus, optimizer


def main():
    """참조용 eig는 이 검증 코드에서 한 번만 호출한다."""
    np.random.seed(42)
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    lam, vec, n = la.power_iteration(A)
    exact = np.max(np.linalg.eig(A)[0])
    error = abs(lam - exact) / abs(exact)
    diff = calculus.derivative(lambda x: x**2, 3)
    assert error < 0.05 and abs(diff - 6) < 1e-4
    result = dict(
        transforms=la.transformations(out),
        eigenvalue=lam,
        eigenvector=vec.tolist(),
        iterations=n,
        reference=exact,
        relative_error=error,
        svd_rmse=la.plot_svd(out),
        derivative=diff,
        max_dot=calculus.gradient_plot(out),
        distances=optimizer.visualize(out),
    )
    log = json.dumps(result, indent=2)
    (out / "math.json").write_text(log, encoding="utf8")
    print(log)


if __name__ == "__main__":
    main()
