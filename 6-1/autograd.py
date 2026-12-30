"""역위상 순회와 NumPy 브로드캐스트의 역연산."""

import numpy as np


def reduce_to(g, shape):
    """순전파에서 복제한 축만큼 기울기를 합친다."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(shape)


def backward(root, seed=None):
    """공유 노드의 미분을 모두 누적한 후 부모 쪽으로 한 번 전파한다."""
    if seed is None:
        if root.data.size != 1:
            raise ValueError("비어 있지 않은 벡터 출력에는 같은 모양의 seed가 필요합니다.")
        seed = np.ones_like(root.data)
    seed = np.asarray(seed, dtype=root.data.dtype)
    if seed.shape != root.data.shape:
        raise ValueError("seed 모양 오류")
    seen, order = set(), []

    def visit(node):
        if node in seen:
            return
        seen.add(node)
        for parent in node.parents:
            visit(parent)
        order.append(node)

    visit(root)
    for node in order:
        if node.parents:
            node.grad.fill(0)
    root.grad[...] += seed
    for node in reversed(order):
        for parent, g in zip(node.parents, node._backward(node.grad)):
            parent.grad += reduce_to(np.asarray(g), parent.data.shape)
