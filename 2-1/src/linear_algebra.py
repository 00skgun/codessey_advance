"""행렬의 작용, 거듭제곱법, 특잇값 분해 실험."""

import numpy as np
import matplotlib.pyplot as plt


def area(points):
    """다각형 넓이를 신발끈 공식으로 구한다. 입력은 2×N이다."""
    x, y = points
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def transformations(out):
    """단위 원과 표식 (1,0)을 함께 변환해 회전도 구분한다."""
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    circle = np.array([np.cos(t), np.sin(t)])
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    matrices = {
        "Rotate 45 deg": [[c, -s], [s, c]],
        "Scale (2, 0.5)": [[2.0, 0], [0, 0.5]],
        "Shear (k=1)": [[1.0, 1.0], [0, 1.0]],
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    result = {}
    for ax, (name, mat) in zip(axes, matrices.items()):
        A = np.array(mat)
        points = A @ circle
        det = float(np.linalg.det(A))
        ratio = area(points) / area(circle)
        error = abs(ratio - abs(det)) / abs(det)
        assert error < 0.01
        result[name] = dict(determinant=det, area_ratio=ratio, relative_error=error)
        for p, style, label in [(circle, "-", "unit circle"), (points, "--", "transformed")]:
            ax.plot(*np.c_[p, p[:, 0]], style, label=label, lw=2)
            ax.plot(*p[:, 0], "o", ms=7, color=ax.lines[-1].get_color())
        ax.set(
            title=f"{name}\narea ratio = {ratio:.3f}",
            xlim=(-2.3, 2.3),
            ylim=(-1.65, 1.65),
            xlabel="x",
            ylabel="y",
            aspect="equal",
        )
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.savefig(out / "transforms.png", dpi=145)
    plt.close(fig)
    return result


def power_iteration(A, tol=1e-10, max_iter=1000):
    """유일한 절댓값 최대 고유쌍을 반복 정규화와 레일리 몫으로 추정한다."""
    A = np.asarray(A, dtype=float)
    v = np.random.default_rng(42).normal(size=A.shape[0])
    v /= np.linalg.norm(v)
    for step in range(1, max_iter + 1):
        y = A @ v
        norm = np.linalg.norm(y)
        if norm == 0:
            raise ValueError("영벡터는 정규화할 수 없습니다.")
        v = y / norm
        lam = v @ (A @ v)
        if np.linalg.norm(A @ v - lam * v) < tol:
            return lam, v, step
    raise ArithmeticError("지배 고유쌍이 주어진 반복 횟수 안에 수렴하지 않았습니다.")


def compress(image, k):
    """A를 U_k, s_k, Vt_k 로 저장한다. 차원보다 큰 k는 가능한 최대값으로 자른다."""
    if k < 1:
        raise ValueError("k는 양수여야 합니다.")
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    return u[:, :k], s[:k], vt[:k, :]


def restore(factors):
    """열별로 특잇값을 곱한 뒤 오른쪽 특이벡터를 적용한다."""
    u, s, vt = factors
    return (u * s) @ vt


def plot_svd(out):
    """작은 이미지의 차원 한계와 k=100이 가능한 행렬을 동시에 비교한다."""
    image = np.load(out.parent / "digits.npy").astype(float) / 255.0
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.5), layout="constrained")
    result = {}
    for axarr, a in zip(axes, [image[:64, :64], image]):
        side = len(a)
        axarr[0].imshow(a, cmap="gray", vmin=0, vmax=1)
        axarr[0].set_title(f"Original  {side} x {side}")
        axarr[0].axis("off")
        errors = []
        for ax, k in zip(axarr[1:], (10, 50, 100)):
            factors = compress(a, k)
            b = restore(factors)
            rmse = np.mean((a - b) ** 2) ** 0.5
            errors.append(rmse)
            size = sum(f.size for f in factors) / a.size
            ax.imshow(b, cmap="gray", vmin=0, vmax=1)
            ax.set_title(
                f"k={k}  (used {len(factors[1])})\nRMSE {rmse:.4f}  |  size {size:.2f}x",
                fontsize=10,
            )
            ax.axis("off")
        assert np.all(np.diff(errors) <= 1e-12)
        result[side] = errors
    fig.savefig(out / "svd.png", dpi=150)
    plt.close(fig)
    return result
