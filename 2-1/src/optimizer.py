"""미분값을 받아 위치를 한 번씩 갱신하는 두 방법."""

import numpy as np
import matplotlib.pyplot as plt


class VanillaGD:
    """x(t+1) = x(t) − lr × grad."""

    def __init__(self, lr):
        """학습률을 설정한다."""
        self.lr = lr

    def step(self, x, g):
        """현재 기울기의 반대 방향으로 이동한다."""
        return x - self.lr * g


class Momentum(VanillaGD):
    """v(t+1) = beta × v(t) + grad."""

    def __init__(self, lr, beta=0.9):
        """속도를 0에서 시작한다."""
        super().__init__(lr)
        self.beta, self.v = beta, 0.0

    def step(self, x, g):
        """과거의 속도를 감쇠시켜 현재 기울기와 더한다."""
        self.v = self.beta * self.v + g
        return x - self.lr * self.v


def path(opt, coeff=1.0, steps=100):
    """(5,5)에서 f=x²+coeff·y²의 등고선을 따라간다."""
    points = [np.array([5.0, 5.0])]
    for _ in range(steps):
        p = points[-1]
        points.append(opt.step(p, p * np.array([2.0, 2.0 * coeff])))
    return np.array(points)


def visualize(out):
    """원형·타원형 문제의 동일 조건 비교 및 이론상 경계 검증."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    result = {}
    grid = np.linspace(-6, 6, 241)
    x, y = np.meshgrid(grid, grid)
    for ax, (c, lr) in zip(axes, [(1, 0.1), (10, 0.01)]):
        ax.contour(
            x,
            y,
            x * x + c * y * y,
            levels=np.geomspace(0.1, 30 + 30 * c, 14),
            colors="#ccdae0",
            linewidths=0.8,
        )
        for opt, style, color in [
            (Momentum(lr), "--", "#dc6839"),
            (VanillaGD(lr), ":", "#005d7b"),
        ]:
            track = path(opt, c)
            label = type(opt).__name__
            result[f"{c}_{label}"] = float(np.linalg.norm(track[-1]))
            ax.plot(*track.T, style, c=color, lw=2.1, label=label, marker=".", ms=3)
        ax.set(title=f"x² + {c}y²   |   lr={lr}", xlabel="x", ylabel="y", aspect="equal")
        ax.legend(loc="lower left")
    assert result["1_VanillaGD"] < 0.1
    fig.savefig(out / "paths.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for lr in [0.1, 0.5, 1.0, 1.1]:
        radii = np.linalg.norm(path(VanillaGD(lr), steps=24), axis=1)
        ax.semilogy(np.maximum(radii, 1e-4), marker=".", label=f"lr={lr}")
        result[f"lr_{lr}_step24"] = float(radii[-1])
    ax.set(
        xlabel="Step", ylabel="Distance to origin (floor 1e-4)", title="Step size on x² + y²"
    )
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)
    fig.savefig(out / "stability.png", dpi=145)
    plt.close(fig)
    return result
