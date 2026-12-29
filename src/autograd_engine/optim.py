"""Оптимизаторы первого порядка: SGD, Momentum и Adam."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .tensor import Tensor


class Optimizer:
    """Базовый класс. Параметры обноваляются на месте в ''p.data''."""

    def __init__(self, params: Sequence[Tensor], lr: float) -> None:
        if lr <=0:
            raise ValueError("Шаг обучения должен быть положительным")
        self.params = list(params)
        self.lr = lr

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class SGD(Optimizer):
    """Градиентный спуск: ''w <- w - lr * g''."""

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad


class Momentum(Optimizer):
    """Спуск с инерацией: ''v <- beta * v + g'',''w <- w - lr * v''."""

    def __init__(self, params: Sequence[Tensor], lr: float, beta: float = 0.9) -> None:
        super().__init__(params, lr)
        self.beta = beta
        self.velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self.velocity, strict=True):
            v *= self.beta
            v += p.grad
            p.data -= self.lr * v


class Adam(Optimizer):
    """Adam: инерация (первый момент) плюс масштаб по осям (второй момент)."""

    def __init__(
        self, 
        params: Sequence[Tensor], 
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps 
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            m *= self.beta1
            m += (1 - self.beta1) * p.grad
            v *= self.beta2
            v += (1 - self.beta2) * p.grad**2
            # Коррекция смещения: в начале m и v занижены, так как стартуют с нуля.
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
