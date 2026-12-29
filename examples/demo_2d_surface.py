"""Сравнкник SGD, Momentum и Adam на двуз 2D-поверхностях.

1. Функция Розенброка ''(1 - w1)^2 + 100 (w2 - w1^2)'': минимум в (1, 1) лежит
на дне длинного изогнутого оврага с крутыми стенками.
2. Седловая точка ''0.5 w1^2 + 0.25 w2^4 - 0.5 w2^2 + 0.25'': градиент по w2
почти нулевой y оси w2 = 0, минимумы находятся в (0, -1) и (0, 1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autograd_engine import SGD, Adam, Momentum, Tensor
from autograd_engine.visualizer import (
    OptimizerFactory,
    evaluate_surface,
    plot_convergence,
    plot_surface_3d,
    save_interactive_html,
    trace_optimizer,
)

OUTPUT = Path(__file__).resolve().parent.parent / "outputs"

def rosenbrock(w1: Tensor, w2: Tensor) -> Tensor:
    return (1.0 - w1) ** 2 + 100.0 * (w2 - w1**2) ** 2


def saddle(w1: Tensor, w2: Tensor) -> Tensor:
    return 0.5 * w1**2 + 0.25 * w2**4 - 0.5 * w2**2 + 0.25


def run_rosenbrock() -> None:
    start = (-1.2, 1.0)
    steps = 3000
    methods: list[tuple[str, OptimizerFactory]] = [
        ("SGD", lambda p: SGD(p, lr=1.5e-3)),
        ("Momentum", lambda p: Momentum(p, lr=5e-4, beta=0.9)),
        ("Adam", lambda p: Adam(p, lr=0.05)),
    ]
    trajectories = [
        trace_optimizer(name, rosenbrock, start, factory, steps) for name, factory in methods
    ]

    x, y, z = evaluate_surface(rosenbrock, xlim=(-1.6, 1.6), ylim=(-0.6, 2.2), resolution=180)
    plot_surface_3d(
        x, y, z, trajectories,
        OUTPUT / "rosebrock_3d.png",
        title="Функция Розенброка: траектории за 3000 шагов (высота log(1 + L))",
        z_transform=np.log1p,
        z_label="log(1 + L)",
        view=(38.0, -125.0),
    )
    plot_convergence(trajectories, OUTPUT / "rosenbrock_loss.png", "Розенброк: сходимость")
    save_interactive_html(
        x, y, z, trajectories,
        OUTPUT / "rosenbrock_3d.html",
        title="Функция Розенброка",
        z_transform=np.log1p,
        z_label="log(1 - L)",
    )

    print("Розенброк (минимум L = 0 в точке (1, 1)):")
    for tr in trajectories:
        end = tr.points[-1]
        print(f"  {tr.name:9s} -> ({end[0]:+.4f}), loss = {tr.losses[-1]:.3e}")


def run_saddle() -> None:
    # Стартуем почти на оси w2 = 0: здесь кривизна по w2 отрицательна, но градиент мал.
    start = (1.5, 0.001)
    steps = 160
    methods: list[tuple[str, OptimizerFactory]] = [
        ("SGD", lambda p: SGD(p, lr=0.05)),
        ("Momentum", lambda p: Momentum(p, lr=0.05, beta=0.9)),
        ("Adam", lambda p: Adam(p, lr=0.05)),
    ]
    trajectories = [
        trace_optimizer(name, saddle, start, factory, steps) for name, factory in methods
    ]

    x, y, z = evaluate_surface(saddle, xlim=(-1.8, 1.8), ylim=(-1.5, 1.5), resolution=160)
    plot_surface_3d(
        x, y, z, trajectories,
        OUTPUT / "saddle_3d.png",
        title="Седловая точка: выход из окрестности (0, 0)",
        view=(32.0, -55.0),
    )
    plot_convergence(trajectories, OUTPUT / "saddle_loss.png", "Седло: сходимость")
    save_interactive_html(
        x, y, z, trajectories, OUTPUT / "saddle_3d.html", title="Седловая точка"
    )

    print("Седло (минимум L = 0 в (0, ±1); шаг, на котором |w2| > 0.5):)")
    for tr in trajectories:
        escaped = int(np.argmax(np.abs(tr.points[:, 1]) > 0.5))
        print(f"  {tr.name:9s} -> шаг {escaped:3d}, финальный loss = {tr.losses[-1]:.3e}")


if __name__ == "__main__":
    run_rosenbrock()
    run_saddle()