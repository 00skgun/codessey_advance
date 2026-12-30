"""XOR 초기화 비교와 MNIST 한 에포크 학습."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from tensor import Tensor
from layer import Linear, ReLU, Softmax, cross_entropy
from optimizer import Adam
from mnist import load

ROOT = Path(__file__).resolve().parent


def network(d, h, c, init, lr, dtype=np.float64):
    rng = np.random.default_rng(42)
    a, b = Linear(d, h, init, rng, dtype), Linear(h, c, init, rng, dtype)
    optimizer = Adam(a.parameters() + b.parameters(), lr=lr)

    def forward(x):
        return b(ReLU()(a(Tensor(x))))

    return forward, optimizer


def step(forward, opt, x, y):
    opt.zero_grad()
    loss = cross_entropy(forward(x), y)
    loss.backward()
    opt.step()
    return float(loss.data)


def xor():
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    results, curves = {}, {}
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for init, color in [("zero", "#6c7990"), ("random", "#db6739"), ("he", "#007c73")]:
        forward, opt = network(2, 16, 2, init, 0.03)
        losses = [float(cross_entropy(forward(x), y).data)]
        for _ in range(100):
            step(forward, opt, x, y)
            losses.append(float(cross_entropy(forward(x), y).data))
        prob = Softmax()(forward(x)).data
        acc = float((prob.argmax(1) == y).mean())
        results[init] = dict(
            initial=losses[0],
            epoch10=losses[10],
            epoch50=losses[50],
            final=losses[-1],
            accuracy=acc,
            p1=prob[:, 1].tolist(),
        )
        curves[init] = losses
        ax.semilogy(losses, label=init.title(), c=color, linewidth=2.2)
    ax.set(
        xlabel="Epoch",
        ylabel="Cross-entropy (log scale)",
        title="XOR   /   same optimizer, three initializations",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/initialization.png", dpi=160)
    np.savetxt(
        ROOT / "learning_curve.csv",
        np.column_stack([np.arange(101), *curves.values()]),
        delimiter=",",
        header="epoch,zero,random,he",
        comments="",
        fmt="%.10g",
    )
    assert abs(results["zero"]["epoch50"] - results["zero"]["initial"]) < 1e-12
    assert results["he"]["accuracy"] >= 0.95 or results["he"]["final"] < 0.1
    return results


def mnist():
    x, y = load("train")
    xt, yt = load("t10k")
    forward, opt = network(784, 128, 10, "he", 0.001, np.float32)
    order = np.random.default_rng(42).permutation(len(x))
    losses = []
    for start in range(0, len(order), 128):
        idx = order[start : start + 128]
        losses.append(step(forward, opt, x[idx], y[idx]))
    pred = np.concatenate(
        [forward(xt[i : i + 512]).data.argmax(1) for i in range(0, len(xt), 512)]
    )
    acc = float((pred == yt).mean())
    np.savetxt(
        ROOT / "mnist_predictions.csv",
        np.column_stack([yt, pred]),
        fmt="%d",
        delimiter=",",
        header="truth,prediction",
        comments="",
    )
    assert acc >= 0.8
    return dict(
        train=len(y),
        test=len(yt),
        epochs=1,
        batches=len(losses),
        correct=int((pred == yt).sum()),
        accuracy=acc,
        first_batch=losses[0],
        last_batch=losses[-1],
    )


if __name__ == "__main__":
    result = json.dumps({"xor": xor(), "mnist": mnist()}, indent=2)
    print(result)
    (ROOT / "experiment.json").write_text(result, encoding="utf8")
