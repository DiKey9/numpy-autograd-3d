"""Минимальный набор слоев нейросети поверх ''Tensor''."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


class Module:
    """Базовый класс: прямой проход и доступ к обучаемым параметрам."""

    def forward(self, x:Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self) -> list[Tensor]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    """Аффинный слой ''y = x @ W + b''."""

    def __init__(
            self,
            in_features: int,
            out_features: int,
            rng: np.random.Generator | None = None,
    ) -> None:
        rng = rng or np.random.default_rng()
        # Инициализация Ксавье (Glorot): сохраняет дипресию сигнала для tanh.
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.weight = Tensor(rng.uniform(-limit, limit, (in_features, out_features)))
        self.bias = Tensor(np.zeros(out_features))

    def forward(self, x: Tensor) -> Tensor:
        # bias формы (out,) растягивается на весь батч: здесь работает _unbroadcast.
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Sequential(Module):
    """Последовательнео применение слоев."""

    def __init__(self, *layers: Module) -> None:
        self.layers = layers

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer.parameters()]


class MSELoss:
    """Среднеквадратичная ошибка."""

    def __call__(self, prediction: Tensor, target: Tensor) -> Tensor:
        # Молчаливый broadcasting (N, 1) - (N,) -> (N, N) является частой ошибкой.
        if prediction.shape != target.shape:
            raise ValueError(f"Формы не совпадают: {prediction.shape} и {target.shape}")
        return ((prediction - target) ** 2).mean()