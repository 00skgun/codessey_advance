"""중심차분으로 각 입력과 파라미터를 독립적으로 검증한다."""

from pathlib import Path
import numpy as np
from tensor import Tensor
from layer import Linear, ReLU, Sigmoid, Softmax, cross_entropy
from optimizer import SGD, Adam

EPS = 1e-5
ROOT = Path(__file__).resolve().parent


def check(name, fn, *inputs):
    for x in inputs:
        x.grad.fill(0)
    fn().backward()
    errors = []
    for x in inputs:
        numerical = np.empty_like(x.data)
        for idx in np.ndindex(x.data.shape):
            old = x.data[idx]
            x.data[idx] = old + EPS
            plus = fn().data
            x.data[idx] = old - EPS
            minus = fn().data
            x.data[idx] = old
            numerical[idx] = (plus - minus) / (2 * EPS)
        norm = np.linalg.norm
        rel = norm(numerical - x.grad) / max(1e-12, norm(numerical) + norm(x.grad))
        errors.append(rel)
        assert rel < 1e-7, (name, rel)
    return f"{name:22s} {max(errors):.4e}   {len(inputs)} inputs"


def main():
    rng = np.random.default_rng(42)
    x = Tensor([[0.4, -0.3, 0.9], [-1.2, 0.5, 0.3]])
    y = Tensor([0.8, 1.2, 2.1])
    w = Tensor(rng.normal(size=x.data.shape))
    rows = ["central difference eps=1e-5 | max relative L2 per input"]
    for name, op in [
        ("add", lambda: x + y),
        ("sub", lambda: x - y),
        ("mul", lambda: x * y),
        ("div", lambda: x / y),
        ("shared", lambda: x * x + x / y - 2 * x),
    ]:
        rows.append(check(name, lambda: (op() * w).sum(), x, y))
    for a, b in [
        ((2, 3), (3, 4)),
        ((3,), (3,)),
        ((3,), (2, 3, 4)),
        ((1, 2, 3), (4, 3, 2)),
        ((2, 3), (3,)),
    ]:
        u, v = Tensor(rng.normal(size=a)), Tensor(rng.normal(size=b))
        rows.append(check("matmul " + str(a) + str(b), lambda: (u @ v).sum(), u, v))
    linear = Linear(3, 3, "xavier", rng)
    rows.append(check("Linear x,w,b", lambda: (linear(x) * w).sum(), x, *linear.parameters()))
    for act in [ReLU(), Sigmoid(), Softmax()]:
        rows.append(check(type(act).__name__, lambda: (act(x) * w).sum(), x))
    rows.append(check("cross_entropy", lambda: cross_entropy(x, [1, 2]), x))
    rows.append(
        check(
            "full network",
            lambda: cross_entropy(linear(Sigmoid()(x)), [1, 2]),
            x,
            *linear.parameters(),
        )
    )
    for opt in [SGD, Adam]:
        q = Tensor([2.0])
        o = opt([q], lr=0.1)
        (q * q).mean().backward()
        o.step()
        np.testing.assert_allclose(q.data, [1.6 if opt is SGD else 1.9])
        o.zero_grad()
        assert q.grad[0] == 0
    log = "\n".join(rows + ["PASS  SGD / Adam / zero_grad"])
    (ROOT / "verification.log").write_text(log, encoding="utf8")
    print(log)


if __name__ == "__main__":
    main()
