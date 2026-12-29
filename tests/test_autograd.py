"""Проверка аналитических градиентов центральными разностями."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from autograd_engine import SGD, Adam, Linear, Momentum, MSELoss, Sequential, Tanh, Tensor
from autograd_engine.tensor import Array, _unbroadcast  # pyright: ignore[reportPrivateUsage]

Fn = Callable[..., Tensor]
BinaryFn = Callable[[Tensor, Tensor], Tensor]
UnaryFn = Callable[[Tensor], Tensor]
RNG = np.random.default_rng(0)

def numerical_grad(fn: Fn, inputs: list[Array], index: int, eps: float = 1e-6) -> Array:
    """(f(x + eps) - f(x - eps)) / (2 eps) для каждого элемента входа ''index''."""
    grad = np.zeros_like(inputs[index])
    for i in np.ndindex(inputs[index].shape):
        values: list[float] = []
        for sign in (1.0, -1.0):
            shifted = [a.copy() for a in inputs]
            shifted[index][i] += sign * eps
            values.append(fn(*map(Tensor, shifted)).item())
        grad[i] = (values[0] - values[1]) / (2 * eps)
    return grad


def check(fn: Fn, *inputs: Array) -> None:
    tensors = [Tensor(a) for a in inputs]
    fn(*tensors).backward()
    for index, tensor in enumerate(tensors):
        expected = numerical_grad(fn, list(inputs), index)
        assert tensor.grad.shape == tensor.data.shape
        assert np.allclose(tensor.grad, expected, rtol=0, atol=1e-6), (
            f"вход {index}: {tensor.grad} != {expected}"
        )


def rand(*shape: int) -> Array:
    return np.asarray(RNG.uniform(-1.0, 1.0, shape))


def positive(*shape: int) -> Array:
    return np.asarray(RNG.uniform(0.5, 2.0, shape))


def weighted(t: Tensor) -> Tensor:
    """Свернть в скадяр с разными весами: ловит перепутанные оси, в отличие от sum()."""
    weights = np.arange(1, t.size + 1, dtype=np.float64).reshape(t.shape) / t.size
    return (t * weights).sum()


BINARY_OPS: list[BinaryFn] = [
    lambda a, b: a + b,
    lambda a, b: a - b,
    lambda a, b: a * b,
    lambda a, b: a / b,
]


@pytest.mark.parametrize("op", BINARY_OPS, ids=["add", "sub", "mul", "div"])
@pytest.mark.parametrize(
    "shapes",
    [((3, 4), (3, 4)), ((3, 4), (4,)), ((3, 1), (1, 4)), ((2, 3, 4), (3, 1)), ((3, 4), ())],
    ids=str,
)
def test_binary_with_broadcasting(
    op: BinaryFn, shapes: tuple[tuple[int, ...], tuple[int, ...]]
) -> None:
    def fn(a: Tensor, b: Tensor) -> Tensor:
        return weighted(op(a, b))

    check(fn, positive(*shapes[0]), positive(*shapes[1]))


UNARY_OPS: list[UnaryFn] = [
    lambda x: -x,
    lambda x: x**3,
    lambda x: x**-0.5,
    lambda x: x**0,
    lambda x: x.relu(),
    lambda x: x.tanh(),
    lambda x: x.sigmoid(),
    lambda x: x.exp(),
    lambda x: x.log(),
    lambda x: x.T,
    lambda x: 2.0 + x,
    lambda x: 2.0 - x,
    lambda x: 2.0 * x,
    lambda x: 2.0 / x,
    lambda x: np.ones((3, 4)) - x,
]


@pytest.mark.parametrize("op", UNARY_OPS)
def test_unary_and_reflected(op: UnaryFn) -> None:
    def fn(x: Tensor) -> Tensor:
        return weighted(op(x))

    check(fn, positive(3, 4))


def test_relu_negative_side() -> None:
    def fn(x: Tensor) -> Tensor:
        return weighted(x.relu())

    check(fn, np.array([-2.0, -0.5, 0.5, 2.0]))


@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("name", ["sum", "mean"])
def test_reductions(name: str, axis: int | tuple[int, ...] | None, keepdims: bool) -> None:
    x = rand(2, 3, 4)
    expected = getattr(np, name)(x, axis=axis, keepdims=keepdims)
    assert np.allclose(getattr(Tensor(x), name)(axis, keepdims).data, expected)

    def fn(t: Tensor) -> Tensor:
        return weighted(getattr(t, name)(axis, keepdims))

    check(fn, x)


@pytest.mark.parametrize(
    "shapes",
    [
        ((3, 4), (4, 2)),
        ((4,), (4,)),
        ((3, 4), (4,)),
        ((4,), (4, 2)),
        ((5, 3, 4), (4, 2)),
        ((2, 1, 3, 4), (5, 4, 2)),
        ((4,), (5, 4, 2)),
        ((5, 3, 4), (4,)),
    ],
    ids=str,
)
def test_matmul(shapes: tuple[tuple[int, ...], tuple[int, ...]]) -> None:
    def fn(a: Tensor, b: Tensor) -> Tensor:
        return weighted(a @ b)

    check(fn, rand(*shapes[0]), rand(*shapes[1]))


def test_composite_expression() -> None:
    def fn(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
        hidden = (x @ w + b).tanh()
        return ((hidden.sigmoid() * hidden.exp() + (hidden**2 + 1.0).log()) / 3.0).mean()

    check(fn, rand(5,3), rand(3, 4), rand(4))


def test_reused_node_accumulates() -> None:
    x = Tensor(3.0)
    y = x * x + x # dy/dx = 2x + 1
    y.backward()
    assert x.grad == pytest.approx(7.0)


def test_leaf_grad_accumulates_between_calls() -> None:
    x = Tensor([1.0, 2.0])
    y = (x * 3.0).sum()
    y.backward()
    y.backward()
    assert np.allclose(x.grad, [6.0, 6.0]) # ровно 2 * 3, без двойного счета внутри графа
    x.zero_grad()
    assert np.allclose(x.grad, 0.0)


def test_backward_requires_scalar() -> None:
    with pytest.raises(ValueError):
        (Tensor([1.0, 2.0]) * 2.0).backward()


def test_deep_graph_has_no_recursion_limit() -> None:
    x = Tensor(1.0)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert x.grad == pytest.approx(1.0)


def test_input_array_is_copied() -> None:
    source = np.ones(3)
    Tensor(source).data[0] = 5.0
    assert source[0] == 1.0


@pytest.mark.parametrize("shape", [(3, 4), (4,), (1, 4), (3, 1), ()])
def test_unbroadcast_shape_and_total(shape: tuple[int, ...]) -> None:
    result = _unbroadcast(np.ones((2, 3, 4)), shape)
    assert result.shape == shape
    assert result.sum() == 24 # свертка ничего не теряет


def test_mlp_parameter_gradients() -> None:
    model = Sequential(Linear(2, 5, RNG), Tanh(), Linear(5, 1, RNG))
    x, y, criterion = Tensor(rand(7, 2)), Tensor(rand(7, 1)), MSELoss()
    criterion(model(x), y).backward()

    for p in model.parameters():
        numeric = np.zeros_like(p.data)
        for i in np.ndindex(p.shape):
            original = p.data[i]
            p.data[i] = original + 1e-6
            plus = criterion(model(x), y). item()
            p.data[i] = original - 1e-6
            minus = criterion(model(x), y).item()
            p.data[i]  = original
            numeric[i] = (plus - minus) / 2e-6
        assert np.allclose(p.grad, numeric, rtol=0, atol=1e-6)


def test_mse_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        MSELoss()(Tensor(np.ones((3, 1))), Tensor(np.ones(3)))


def test_optimizer_steps() -> None:
    def run(cls: type[SGD] | type[Momentum] | type[Adam], steps: int) -> float:
        w = Tensor(1.0)
        optimizer = cls([w], lr=0.1)
        for _ in range(steps):
            optimizer.zero_grad()
            (w * 2.0).backward() # градиент всегда 2
            optimizer.step()
        return w.item()

    assert run(SGD, 2) == pytest.approx(1.0 - 0.2 - 0.2)
    assert run(Momentum, 2) == pytest.approx(1.0 - 0.2 - 0.1 * (0.9 * 2 + 2))
    assert run(Adam, 1) == pytest.approx(0.9)  # первый шаг Adam по модулю равен lr