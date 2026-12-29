"""3D-визуализация поверхности потерь и траекторий оптимизаторов."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg") # рисуем в файлы, графическое окно не требуется

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go  # pyright: ignore[reportMissingImports]

from .optim import Optimizer
from .tensor import Array, Tensor

LossFn = Callable[[Tensor, Tensor], Tensor]
OptimizerFactory = Callable[[list[Tensor]], Optimizer]

COLORS: dict[str, str] = {"SGD": "#e41a1c", "Momentum": "#ff9f00", "Adam": "#00d5ff"}

@dataclass(frozen=True)
class Trajectory:
    """Путь одного оптимизатора: точки (w1, w2) и значения потерь в них."""

    name: str
    points: Array # форма (steps + 1, 2)
    losses: Array # форма (steps + 1,)

    @property
    def color(self) -> str:
        return COLORS.get(self.name, "#ffffff")

def trace_optimizer(
        name: str,
        loss_fn: LossFn,
        start: tuple[float, float],
        make_optimizer: OptimizerFactory,
        steps: int,
) -> Trajectory:
    """Запустить оптимизатор из точки ''start'' и записать весь путь."""
    w1, w2 = Tensor(start[0]), Tensor(start[1])
    optimizer = make_optimizer([w1, w2])
    points: list[tuple[float, float]] = []
    losses: list[float] = []

    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = loss_fn(w1, w2)
        points.append((w1.item(), w2.item()))
        losses.append(loss.item())
        if step < steps:
            loss.backward()
            optimizer.step()

    return Trajectory(name, np.array(points), np.array(losses))

def evaluate_surface(
        loss_fn: LossFn,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        resolution: int = 160,
) -> tuple[Array, Array, Array]:
    """Посчитать поэлементарную функцию потерь на сетке одним проходом."""
    x, y = np.meshgrid(np.linspace(*xlim, resolution), np.linspace(*ylim, resolution))
    z = loss_fn(Tensor(x), Tensor(y)).data
    return x, y, z

def _identity(z: Array) -> Array:
    return z

def plot_surface_3d(
        x: Array,
        y: Array,
        z: Array,
        trajectories: Sequence[Trajectory],
        path: Path,
        title: str,
        z_transform: Callable[[Array], Array] = _identity,
        z_label: str = "L",
        labels: tuple[str, str] = ("w1", "w2"),
        view: tuple[float, float] = (35.0, -120.0),
) -> None:
    """PNG: 3D-поверхность с проекцией контуров и вид сверху с теми же путями.

    ''z_transform'' (например, ''np.log1p'') меняет только высоту на графике,
    чтобы узкое дно оврага не терялось на фоне высоких склонов.
    """
    height = z_transform(z)
    span = float(height.max() - height.min())
    floor = float(height.min()) - 0.45 * span
    lift = 0.02 * span # чуть приподнимаем линии над поверхностью

    fig = plt.figure(figsize=(17, 8))
    # computed_zorder=False: порядок отрисовки задаем сами, иначе пути «тонут».
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax.contourf(x, y, height, levels=30, zdir="z", offset=floor, cmap="viridis", zorder=0)
    ax.plot_surface(x, y, height, cmap="viridis", alpha=0.75, linewidth=0, zorder=1)

    top = fig.add_subplot(1, 2, 2)
    filled = top.contourf(x, y, height, levels=40, cmap="viridis")
    fig.colorbar(filled, ax=top, label=z_label)

    for i, tr in enumerate(trajectories):
        px, py = tr.points[:, 0], tr.points[:, 1]
        # Пути часто совпадают: каждый следующий рисуем тоньше, чтобы видеть нижние.
        width = max(6.5 - 2.3 * i, 1.6)
        pz = z_transform(tr.losses) + lift
        ax.plot(px, py, pz, color=tr.color, lw=width, label=tr.name, zorder=5 + i)
        ax.scatter(px[-1], py[-1], pz[-1], color=tr.color, s=60, edgecolor="k", zorder=10)
        top.plot(px, py, color=tr.color, lw=width, label=tr.name)
        top.scatter(px[-1], py[-1], color=tr.color, s=60, edgecolor="k", zorder=5)

    start = trajectories[0]
    ax.scatter(
        start.points[0, 0], start.points[0, 1], z_transform(start.losses[:1])[0] + lift,
        color="white", edgecolor="k", s=90, label="старт", zorder=11
    )
    top.scatter(
        start.points[0, 0], start.points[0, 1],
        color="white", edgecolor="k", s=90, label="старт", zorder=6,
    )

    ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=z_label, zlim=(floor, height.max()))
    ax.view_init(*view)
    ax.legend(loc="upper left")
    top.set(xlabel=labels[0], ylabel=labels[1], xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    top.set_title("Вид сверху")
    top.legend()
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)

def plot_convergence(trajectories: Sequence[Trajectory], path: Path, title: str) -> None:
    """PNG: значение потерь по шагам в логарифмическом масштабе."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for tr in trajectories:
        ax.plot(np.maximum(tr.losses, 1e-12), color=tr.color, lw=2, label=tr.name)
    # symlog нужен, если потери бывают отрицательными.
    if min(tr.losses.min() for tr in trajectories) >= 0:
        ax.set_yscale("log")
    ax.set(xlabel="шаг", ylabel="loss", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)

def save_interactive_html(
        x: Array,
        y: Array,
        z: Array,
        trajectories: Sequence[Trajectory],
        path: Path,
        title: str,
        z_transform: Callable[[Array], Array] = _identity,
        z_label: str = "L",
        labels: tuple[str, str] = ("w1", "w2"),
) -> None:
    """Интерактивный Plotly-график (plotly.js загружается из CDN)."""
    height = z_transform(z)
    lift = 0.01 * float(height.max() - height.min())
    figure = go.Figure(
        go.Surface(x=x, y=y, z=height, colorscale="Viridis", opacity=0.85, showscale=False)
    )
    for tr in trajectories:
        figure.add_trace(
            go.Scatter3d(
                x=tr.points[:, 0],
                y=tr.points[:, 1],
                z=z_transform(tr.losses) + lift,
                mode="lines",
                name=tr.name,
                line={"color":tr.color, "width": 7},
                customdata=np.stack([np.arange(len(tr.losses)), tr.losses], axis=1),
                hovertemplate="шаг %{customdata[0]}<br>loss %{customdata[1]:.5g}",
            )
        )
    figure.update_layout(
        title=title,
        scene={"xaxis_title": labels[0], "yaxis_title": labels[1], "zaxis_title": z_label},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(path, include_plotlyjs="cdn")