"""각 연산은 결과와 상류 기울기를 입력 미분으로 바꾸는 함수를 묶는다."""

import numpy as np
import autograd


def tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)


class Tensor:
    __array_priority__ = 1000

    def __init__(self, data, parents=(), backward_fn=lambda g: ()):
        a = np.asarray(data)
        self.data = a if a.dtype.kind == "f" else a.astype(float)
        self.grad = np.zeros_like(self.data)
        self.parents = parents
        self._backward = backward_fn

    def backward(self, seed=None):
        autograd.backward(self, seed)

    def __add__(self, other):
        b = tensor(other)
        return Tensor(self.data + b.data, (self, b), lambda g: (g, g))

    __radd__ = __add__

    def __sub__(self, other):
        b = tensor(other)
        return Tensor(self.data - b.data, (self, b), lambda g: (g, -g))

    def __rsub__(self, other):
        return tensor(other) - self

    def __mul__(self, other):
        b = tensor(other)
        return Tensor(self.data * b.data, (self, b), lambda g: (g * b.data, g * self.data))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = tensor(other)
        return Tensor(
            self.data / b.data, (self, b), lambda g: (g / b.data, -g * self.data / b.data**2)
        )

    def __rtruediv__(self, other):
        return tensor(other) / self

    def __matmul__(self, other):
        b = tensor(other)
        x, y = self.data, b.data

        def vjp(g):
            # 벡터를 행 또는 열로 승격한 뒤, 각 입력의 원래 차원으로 복원한다.
            a2 = x[None, :] if x.ndim == 1 else x
            b2 = y[:, None] if y.ndim == 1 else y
            if y.ndim == 1:
                g = np.expand_dims(g, -1)
            if x.ndim == 1:
                g = np.expand_dims(g, -2)
            da = g @ b2.swapaxes(-1, -2)
            db = a2.swapaxes(-1, -2) @ g
            return (
                da.squeeze(-2) if x.ndim == 1 else da,
                db.squeeze(-1) if y.ndim == 1 else db,
            )

        return Tensor(x @ y, (self, b), vjp)

    def __rmatmul__(self, other):
        return tensor(other) @ self

    def sum(self):
        return Tensor(self.data.sum(), (self,), lambda g: (np.ones_like(self.data) * g,))

    def mean(self):
        return self.sum() / self.data.size
