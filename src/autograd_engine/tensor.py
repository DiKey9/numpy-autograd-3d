"""Ядро движка: тензор, граф вычислений и обратное распространение ошибки.

Идея reverse-mode автодифференцирования:

1. Во время прямого прохода каждая операция создает новый ''Tensor'' и запоминает 
своих родителей  (''_prev'') и локальное проиизводное (''_backward'').
2. ''backward()'' топологически сортирует получившийся DAG и вызывает локальные
правила от выхода к листьям, накапливая градиенты по цепному правилу.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

Array: TypeAlias = npt.NDArray[np.float64]
Axis: TypeAlias = int | tuple[int, ...] | None
TensorLike: TypeAlias = "Tensor | float | int | list[Any] | npt.NDArray[Any]"


def _noop() -> None:
    """Обратный проход листа графа: дальше передавать градиент некуда."""


def _unbroadcast(grad: Array, target_shape: tuple[int, ...]) -> Array:
    """Свернуть градиент обратно к форме операнда, учавствовавшего в broadcasting.
    
    Broadcasting копирует значения вдоль некоторых осей. Если один элемент был
    использован k раз, его градиент равен сумме k вкладов. Поэтому:

    1. суммируем ведущие оси, которых у операнда не было;
    2. суммируем (с ''keepsims'') оси, где у операнда был размер 1. а стал больше.

    Пример: ''X (32, 4) + b (4,)'' дает градиент (32, 4), для ''b'' он
    суммирует по оси 0 до формы (4,).
    """
    extra = grad.ndim - len(target_shape)
    if extra > 0:
        grad = np.asarray(grad.sum(axis=tuple(range(extra))))

    stretched = tuple(
        axis
        for axis, (got, want) in enumerate(zip(grad.shape, target_shape, strict=True))
        if want == 1 and got != 1
    )
    if stretched:
        grad = np.asarray(grad.sum(axis=stretched, keepdims=True))
    return grad.reshape(target_shape)


class Tensor:
    """Многомерный массив, который помнит, как был получен.
    
    Attributes:
        data: значения (всегда ''float64''; входной массив копируется).
        grad: накопленный градиент той же формы, что и ''data''.
    """

    # Без этого ''ndarray + Tensor'' NumPy попытался бы выполнить поэлементарно сам.
    # С ''None'' NumPy уступает, и вызвается ''Tensor.__radd__''.
    __array_ufunc__ = None

    def __init__(
        self,
        data: TensorLike,
        _children: Iterable[Tensor] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, Tensor):
            data = data.data
        self.data: Array = np.array(data,dtype=np.float64)
        self.grad: Array = np.zeros_like(self.data)
        self._backward: Callable[[], None] = _noop
        self._prev: set[Tensor] = set(_children)
        self._op: str = _op

    # ------------------------------------------------------------------ служебное
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def item(self) -> float:
        """Вернуть значение скалярного тензора как ''float''."""
        return float(self.data.item())  

    def __repr__(self) -> str:
        op = f", op={self._op!r}" if self._op else ""
        return f"Tensor(shape={self.shape}{op}, data={self.data})"

    @staticmethod
    def _lift(value: TensorLike) -> Tensor:
        """Превратить константу в лист графа; тензор вернуть как есть."""
        return value if isinstance(value, Tensor) else Tensor(value)

    # ------------------------------------------------------- бинарные операции
    def __add__(self, other: TensorLike) -> Tensor:
        rhs = self._lift(other)
        out = Tensor(self.data + rhs.data, (self, rhs), "+")

        def _backward() -> None:
            # d(a+b)/da = 1, d(a+b)/db = 1
            self.grad += +_unbroadcast(out.grad, self.shape)
            rhs.grad += _unbroadcast(out.grad, rhs.shape)

        out._backward = _backward
        return out

    def __mul__(self, other: TensorLike) -> Tensor:
        rhs = self._lift(other)
        out = Tensor(self.data * rhs.data, (self,rhs), "*")

        def _backward() -> None:
            self.grad += +_unbroadcast(out.grad * rhs.data, self.shape)
            rhs.grad += _unbroadcast(out.grad * self.data, rhs.shape)

        out._backward = _backward
        return out

    def __truediv__(self, other: TensorLike) -> Tensor:
        rhs = self._lift(other)
        out = Tensor(self.data / rhs.data, (self, rhs), "/")

        def _backward() -> None:
            # d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
            self.grad += _unbroadcast(out.grad / rhs.data, self.shape)
            rhs.grad += _unbroadcast(-out.grad * self.data / rhs.data**2, rhs.shape)

        out._backward = _backward
        return out

    def __pow__(self, exponent: int | float) -> Tensor:
        if not isinstance(exponent, (int, float)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("Поддерживается только числовой показатель степени")
        out = Tensor(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # При exponent == 0 производная равна нулю (иначе в x=0 получим nan).
            if exponent !=0:
                self.grad += out.grad * exponent * self.data ** (exponent - 1)

        out._backward = _backward
        return out

    def __neg__(self) -> Tensor:
        out = Tensor(-self.data, (self,), "neg")

        def _backward() -> None:
            self.grad += -out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: TensorLike) -> Tensor:
        return self + (-self._lift(other))

    def __radd__(self, other: TensorLike) -> Tensor:
        return self._lift(other) + self

    def __rsub__(self, other: TensorLike) -> Tensor:
        return self._lift(other) - self

    def __rmul__(self, other: TensorLike) -> Tensor:
        return self._lift(other) * self

    def __rtruediv__(self, other: TensorLike) -> Tensor:
        return self._lift(other) / self

    # --------------------------------------------------------- матричные операции
    def __matmul__(self, other: TensorLike) -> Tensor:
        """Матричное произведение, включая 1-D векторы и батчи матриц."""
        rhs = self._lift(other)
        out = Tensor(self.data @ rhs.data, (self, rhs), "@")

        def _backward() -> None:
            # Приводим векторы к матрицаам по правилу NumPy: a -> (1, n), b -> (n, 1).
            a = self.data[None, :] if self.ndim == 1 else self.data
            b = rhs.data[:, None] if rhs.ndim == 1 else rhs.data
            batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
            g = out.grad.reshape((*batch, a.shape[-2], b.shape[-1]))

            # Для C = A @ B: dL/dA = G @ B^T, dL/dB = A^T @ G
            grad_a = np.asarray(g @ np.swapaxes(b, -1, -2))
            grad_b = np.asarray(np.swapaxes(a, -1, -2) @ g)

            self.grad += _unbroadcast(grad_a, a.shape).reshape(self.shape)
            rhs.grad += _unbroadcast(grad_b, b.shape).reshape(rhs.shape)

        out._backward = _backward
        return out

    def __rmatmul__(self, other: TensorLike) -> Tensor:
        return self._lift(other) @ self

    @property
    def T(self) -> Tensor:
        """Транспонирование (для N-D, как в NumPy, порядок осей обращается)."""
        out = Tensor(self.data.T, (self,), "T")

        def _backward() -> None:
            self.grad += out.grad.T

        out._backward =_backward
        return out

    # ------------------------------------------------------------------- редукции
    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        # Any: стабы NumPy не принимают axis типа «int | tuple | None» вместе с keepsims.
        data: Any =self.data
        total = data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(total, (self,), "sum")

        def _backward() -> None:
            g = out.grad
            # Возвращаем свернутые оси, чтобы broadcasting пошел по нужным.
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        total = self.sum(axis=axis, keepdims=keepdims)
        # Во сколько раз уменьшилось число элементов = по скольким усредняем.
        return total * (total.size / self.size)

    # ---------------------------------------------------------------- нелинейности
    def _unary(self, value: Array, local_grad: Callable[[], Array], op: str) -> Tensor:
        """Общий шаблон поэлементной функции: dL/dx = dL/dy * dy/dx."""
        out = Tensor(value, (self,), op)

        def _backward() -> None:
            self.grad += out.grad * local_grad()

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        # В точке 0 берем субградиент 0.
        return self._unary(
            np.maximum(self.data, 0.0),
            lambda: (self.data > 0).astype(np.float64),
            "relu",
        )

    def  tanh(self) -> Tensor:
        t = np.tanh(self.data)
        return self._unary(t, lambda: 1.0 - t**2, "tanh")

    def sigmoid(self) -> Tensor:
        # тождество sigmoid(x) = (1 + tanh(x/2) / 2) не переполняется при больших |x|.
        s = 0.5 * (1.0 + np.tanh(0.5 *self.data))
        return self._unary(s, lambda: s * (1.0 - s), "sigmoid")

    def exp(self) -> Tensor:
        e = np.exp(self.data)
        return self._unary(e, lambda: e, "exp")

    def log(self) -> Tensor:
        return self._unary(np.log(self.data), lambda: 1.0 / self.data, "log")

    # ------------------------------------------------------------ обратный проход
    def _topological_order(self) -> list[Tensor]:
        """Узлы графа в порядке «родители раньше потомков».
        
        Интеративный DFS вместо рекурсии: динная цепочка операций не упрется
        в лимит рекурсии Python.
        """
        order: list[Tensor] = []
        visited: set[Tensor] = set()
        stack: list[tuple[Tensor, bool]] = [(self,False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in node._prev if p not in visited)
        return order

    def backward(self) -> None:
        """Вычислить градиенты скалярного выхода по всем узлам графа.
        
        Градиенты листьев накапливаются между вызовами (как в PyTorch), поэтому
        перед новым шагом оптимизации нужен ''zero_grad()''. Градиенты
        промежуточных узлов обнуляются, чтобы повторный вызов не считал дважды.
        """
        if self.size != 1:
            raise ValueError(f"backward() требует скаляр, получена форма {self.shape}")

        order = self._topological_order()
        for node in order:
            if node._prev:
                node.zero_grad()

        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            node._backward()

    def zero_grad(self) -> None:
        self.grad = np.zeros_like(self.data)
