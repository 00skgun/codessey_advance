"""중심차분과 등고선에서의 기울기."""

import numpy as np
import matplotlib.pyplot as plt


def derivative(f, x, h=1e-5):
    """중심차분은 f(x+h)와 f(x-h)의 차를 2h로 나눈다."""
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient_plot(out):
    """f=x²+y²에서 접선 (-y,x)와 기울기 (2x,2y)를 비교한다."""
    line = np.linspace(-4.5, 4.5, 241)
    x, y = np.meshgrid(line, line)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    cs = ax.contour(x, y, x * x + y * y, levels=[1, 4, 9, 16], colors="#6797ad")
    ax.clabel(cs)
    t = np.arange(6) * np.pi / 3
    v = np.array([np.cos(t), np.sin(t)])
    p = np.hstack([v, 3 * v])
    tangent = np.array([-p[1], p[0]])
    grad = 2 * p
    dot = np.sum(tangent * grad, axis=0)
    assert np.allclose(dot, 0)
    ax.quiver(*p, *grad, angles="xy", scale_units="xy", scale=5, color="#d04a19", width=0.008)
    ax.quiver(
        *p, *tangent, angles="xy", scale_units="xy", scale=4, color="#00786a", width=0.006
    )
    ax.set(
        xlabel="x", ylabel="y", aspect="equal", title="Gradient (orange) and tangent (green)"
    )
    fig.savefig(out / "gradient.png", dpi=140)
    plt.close(fig)
    return float(np.abs(dot).max())
