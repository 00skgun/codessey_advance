"""밀집층, 세 활성화 함수, 안정적인 분류 손실."""

import numpy as np
from tensor import Tensor


class Linear:
    def __init__(self, n_in, n_out, init="he", rng=None, dtype=np.float64):
        rng = np.random.default_rng(42) if rng is None else rng
        scale = {
            "zero": 0.0,
            "random": 1.0,
            "he": np.sqrt(2 / n_in),
            "xavier": np.sqrt(2 / (n_in + n_out)),
        }[init.lower()]
        self.w = Tensor((rng.standard_normal((n_in, n_out)) * scale).astype(dtype))
        self.b = Tensor(np.zeros(n_out, dtype=dtype))

    def __call__(self, x):
        return x @ self.w + self.b

    def parameters(self):
        return [self.w, self.b]


class ReLU:
    def __call__(self, x):
        return Tensor(np.maximum(x.data, 0), (x,), lambda g: (g * (x.data > 0),))


class Sigmoid:
    def __call__(self, x):
        s = np.exp(-np.logaddexp(0, -x.data))
        return Tensor(s, (x,), lambda g: (g * s * (1 - s),))


class Softmax:
    def __call__(self, x):
        e = np.exp(x.data - x.data.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        return Tensor(p, (x,), lambda g: (p * (g - (g * p).sum(-1, keepdims=True)),))


def cross_entropy(logits, labels):
    """합성 미분 (softmax − one_hot) / N. 로그는 최대값을 뺀 뒤 계산한다."""
    n = len(labels)
    z = logits.data - logits.data.max(1, keepdims=True)
    denom = np.exp(z).sum(1)
    loss = (np.log(denom) - z[np.arange(n), labels]).mean()
    diff = Softmax()(logits).data.copy()
    diff[np.arange(n), labels] -= 1
    return Tensor(loss, (logits,), lambda g: (g * diff / n,))
