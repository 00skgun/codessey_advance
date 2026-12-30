"""미니배치 갱신 전에는 잎 텐서에 남은 기울기를 비운다."""

import numpy as np


class SGD:
    def __init__(self, parameters, lr=0.01):
        self.params, self.lr = list(parameters), lr

    def zero_grad(self):
        for p in self.params:
            p.grad.fill(0)

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad


class Adam(SGD):
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(parameters, lr)
        self.a, self.b, self.eps, self.t = beta1, beta2, eps, 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.a * self.m[i] + (1 - self.a) * p.grad
            self.v[i] = self.b * self.v[i] + (1 - self.b) * p.grad**2
            m = self.m[i] / (1 - self.a**self.t)
            v = self.v[i] / (1 - self.b**self.t)
            p.data -= self.lr * m / (np.sqrt(v) + self.eps)
