"""Обучение мини-MLP и проекция траекторий весов на 3D-ландшафт потерь.

У сети больше двух параметров (37 для 1 -> 12 -> 1), поэтому весь ландшафт
нельзя нарисовать напрямую. Стандартный прием (Li et al., 2018): взять две
ортогональные направления в пространстве весов и посчитать потерю на плоскости

    theta(alpha, beta) = theta* + alpha * d1 + beta * d2.

Направления d1 и d2 здесь - две главные компоненты (PCA через SVD) самих
траекторий оптимизации, поэтому плоскость проходит максимально близко
ко всем трем путям.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from autograd_engine import (
    SGD,
    Adam,
    Linear,
    Momentum,
    MSELoss,
    Optimizer,
    Sequential,
    Tanh,
    Tensor,
)
from autograd_engine.tensor import Array
from autograd_engine.visualizer import (
    OptimizerFactory,
    Trajectory,
    plot_convergence,
    plot_surface_3d,
    save_interactive_html,
)

OUTPUT = Path(__file__).resolve().parent.parent / "outputs"

def flatten_params(model: Sequential) -> Array:
    return np.concatenate([p.data.ravel() for p in model.parameters()])


def load_flat_params(model: Sequential, flat: Array) -> None:
    offset = 0
    for p in model.parameters():
        n = p.size
        p.data[...] = flat[offset : offset + n].reshape(p.shape)
        offset += n


def train_mlp(
    name: str,
    base_model: Sequential,
    x: Tensor,
    y: Tensor,
    make_optimizer: OptimizerFactory,
    steps: int,
) -> tuple[Trajectory, list[Array]]:
    model = deepcopy(base_model)
    criterion = MSELoss()
    optimizer: Optimizer = make_optimizer(model.parameters())
    weights: list[Array] = []
    losses: list[float] = []

    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        weights.append(flatten_params(model).copy())
        losses.append(loss.item())
        if step < steps:
            loss.backward()
            optimizer.step()

    # points заполним после построения общей PCA-плоскости.
    return Trajectory(name, np.empty((steps + 1, 2)), np.array(losses)), weights


def pca_plane(weight_histories: list[list[Array]]) -> tuple[Array, Array, Array, float]:
    """Две главные компоненты объединения всех траекторий (через SVD)."""
    all_weights = np.vstack([np.array(h) for h in weight_histories])
    center = all_weights.mean(axis=0)
    _, singular, vh = np.linalg.svd(all_weights - center, full_matrices=False)
    variance = singular**2
    explained = float((variance[0] + variance[1]) / variance.sum())
    return center, vh[0], vh[1], explained


def main() -> None:
    rng = np.random.default_rng(42)
    xs = np.linspace(-np.pi, np.pi, 64, dtype=np.float64)[:, None]
    ys = np.sin(2.0 * xs)
    x_t, y_t = Tensor(xs), Tensor(ys)

    base = Sequential(Linear(1, 12, rng), Tanh(), Linear(12, 1, rng))
    steps = 600
    methods: list[tuple[str, OptimizerFactory]] = [
        ("SGD", lambda p: SGD(p, lr=0.05)),
        ("Momentum", lambda p: Momentum(p, lr=0.02, beta=0.9)),
        ("Adam", lambda p: Adam(p, lr=0.03)),
    ]

    raw: list[Trajectory] = []
    histories: list[list[Array]] = []
    for name, factory in methods:
        tr, hist =  train_mlp(name, base, x_t, y_t, factory, steps)
        raw.append(tr)
        histories.append(hist)

    center, d1, d2, explained = pca_plane(histories)
    basis = np.vstack([d1, d2]) # (2, D), строки ортонормированы
    projected = [
        Trajectory(tr.name, (np.array(hist) - center) @ basis.T, tr.losses)
        for tr, hist in zip(raw, histories, strict=True)
    ]

    all_coords = np.vstack([tr.points for tr in projected])
    pad = 0.25 * (all_coords.max(axis=0) - all_coords.min(axis=0))
    lo, hi = all_coords.min(axis=0) - pad, all_coords.max(axis=0) + pad

    resolution = 70
    grid_a, grid_b = np.meshgrid(
        np.linspace(lo[0], hi[0], resolution),
        np.linspace(lo[1], hi[1], resolution),
    )
    surface = np.empty_like(grid_a)
    probe = deepcopy(base)
    criterion = MSELoss()
    for i in range(resolution):
        for j in range(resolution):
            load_flat_params(probe, center + grid_a[i, j] * d1 + grid_b[i, j] * d2)
            surface[i, j] = criterion(probe(x_t), y_t).item()

    plot_surface_3d(
        grid_a, grid_a, surface, projected,
        OUTPUT / "mlp_landscape_3d.png",
        title=f"MLP (37 весов) на плоскости PCA ({explained:.0%} разброса траекторий)",
        z_transform=np.log1p,
        z_label="log(1 + MSE)",
        labels=("PC1", "PC2"),
        view=(35.0, -135.0)
    )
    plot_convergence(projected, OUTPUT / "mlp_loss.png", "MLP: сходимость (настоящий MSE)")
    save_interactive_html(
        grid_a, grid_a, surface, projected,
        OUTPUT / "mlp_landscape_3d.html",
        title="Ландшафт потерь MLP в проекции PCA",
        z_transform=np.log1p,
        z_label="log(1 + MSE)",
        labels=("PC1", "PC2"),
    )

    print(f"MLP (1 -> 12 -> 1, задача sin(2x), PCA объясняет {explained:.1%} разброса:)")
    for tr in projected:
        print(f"   {tr.name:9s} -> финальный MSE = {tr.losses[-1]:.5f}")


if __name__ == "__main__":
    main()