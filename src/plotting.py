"""Funciones reutilizables para graficar curvas de aprendizaje y comparativas A vs B."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

REQUIRED_COLUMNS = {"episode", "reward", "avg_loss", "epsilon"}


def compute_moving_average(
    values: Sequence[float] | np.ndarray,
    window: int = 20,
) -> np.ndarray:
    """Calcula la media móvil con soporte para ventanas parciales al inicio."""
    if window <= 0:
        raise ValueError(f"window debe ser positiva, se recibió {window}.")
    series = pd.Series(np.asarray(values, dtype=np.float64))
    return series.rolling(window=window, min_periods=1).mean().to_numpy()


def load_metrics_csv(csv_path: Path | str) -> pd.DataFrame:
    """Carga un CSV de métricas por episodio y valida las columnas requeridas."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"El archivo {csv_path} no contiene las columnas requeridas: {sorted(missing)}."
        )
    if "seed" not in df.columns:
        df = df.copy()
        df["seed"] = 0
    return df.sort_values(["seed", "episode"]).reset_index(drop=True)


def _aggregate_by_episode(
    df: pd.DataFrame,
    column: str,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Agrega una métrica por episodio para una o múltiples semillas."""
    unique_seeds = int(df["seed"].nunique())
    if unique_seeds <= 1:
        ordered = df.sort_values("episode")
        episodes = ordered["episode"].to_numpy(dtype=np.int64)
        raw = ordered[column].to_numpy(dtype=np.float64)
        effective_window = max(1, min(window, len(raw)))
        smooth = compute_moving_average(raw, window=effective_window)
        return episodes, raw, smooth, None, unique_seeds

    smoothed_frames: list[pd.DataFrame] = []
    for seed, group in df.groupby("seed", sort=True):
        ordered = group.sort_values("episode").copy()
        effective_window = max(1, min(window, len(ordered)))
        ordered["smooth"] = compute_moving_average(
            ordered[column].to_numpy(dtype=np.float64),
            window=effective_window,
        )
        ordered["seed"] = seed
        smoothed_frames.append(ordered[["episode", column, "smooth"]])

    combined = pd.concat(smoothed_frames, ignore_index=True)
    grouped_raw = combined.groupby("episode", sort=True)[column].mean()
    grouped_smooth = combined.groupby("episode", sort=True)["smooth"].agg(["mean", "std"])
    episodes = grouped_smooth.index.to_numpy(dtype=np.int64)
    raw_mean = grouped_raw.to_numpy(dtype=np.float64)
    smooth_mean = grouped_smooth["mean"].to_numpy(dtype=np.float64)
    smooth_std = grouped_smooth["std"].fillna(0.0).to_numpy(dtype=np.float64)
    return episodes, raw_mean, smooth_mean, smooth_std, unique_seeds


def plot_single_run(
    df: pd.DataFrame,
    title: str,
    output_path: Path | str | None = None,
    window: int = 20,
) -> Figure:
    """Grafica la recompensa cruda y la media móvil de una única condición experimental."""
    if "seed" not in df.columns:
        df = df.copy()
        df["seed"] = 0

    episodes, raw, smooth, std, n_seeds = _aggregate_by_episode(df, "reward", window=window)
    effective_window = max(1, min(window, len(episodes)))

    fig, ax = plt.subplots(figsize=(10, 5))
    color = "#1f77b4"
    if n_seeds <= 1:
        ax.plot(episodes, raw, color=color, alpha=0.25, linewidth=1.0, label="Recompensa cruda")
        ax.plot(
            episodes,
            smooth,
            color=color,
            linewidth=2.2,
            label=f"Media móvil (ventana={effective_window})",
        )
    else:
        ax.plot(
            episodes,
            smooth,
            color=color,
            linewidth=2.2,
            label=f"Media móvil ({n_seeds} semillas, ventana={effective_window})",
        )
        assert std is not None
        ax.fill_between(
            episodes,
            smooth - std,
            smooth + std,
            color=color,
            alpha=0.2,
            label="±1 desvío estándar",
        )

    ax.set_title(title)
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def plot_comparison(
    baseline_df: pd.DataFrame,
    replay_df: pd.DataFrame,
    output_path: Path | str | None = None,
    window: int = 20,
    solved_threshold: float = 475.0,
) -> Figure:
    """Genera la figura comparativa entre Agente A (sin replay) y Agente B (con replay)."""
    if "seed" not in baseline_df.columns:
        baseline_df = baseline_df.copy()
        baseline_df["seed"] = 0
    if "seed" not in replay_df.columns:
        replay_df = replay_df.copy()
        replay_df["seed"] = 0

    fig, (ax_reward, ax_loss) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    series_specs = [
        (baseline_df, "Agente A: Baseline (sin Replay)", "#d95f02"),
        (replay_df, "Agente B: Hippocampus (con Replay)", "#1b9e77"),
    ]

    for df, label, color in series_specs:
        episodes, raw, smooth, std, n_seeds = _aggregate_by_episode(df, "reward", window=window)
        effective_window = max(1, min(window, len(episodes)))
        if n_seeds <= 1:
            ax_reward.plot(episodes, raw, color=color, alpha=0.25, linewidth=1.0)
            ax_reward.plot(
                episodes,
                smooth,
                color=color,
                linewidth=2.2,
                label=f"{label} (MM-{effective_window})",
            )
        else:
            ax_reward.plot(
                episodes,
                smooth,
                color=color,
                linewidth=2.2,
                label=f"{label} ({n_seeds} semillas, MM-{effective_window})",
            )
            assert std is not None
            ax_reward.fill_between(
                episodes,
                smooth - std,
                smooth + std,
                color=color,
                alpha=0.2,
            )

        loss_ep, _, loss_smooth, loss_std, _ = _aggregate_by_episode(df, "avg_loss", window=window)
        ax_loss.plot(loss_ep, loss_smooth, color=color, linewidth=2.0, label=f"{label} - Loss")
        if loss_std is not None and n_seeds > 1:
            ax_loss.fill_between(
                loss_ep,
                np.maximum(0.0, loss_smooth - loss_std),
                loss_smooth + loss_std,
                color=color,
                alpha=0.18,
            )

    ax_reward.axhline(
        solved_threshold,
        color="#555555",
        linestyle=":",
        linewidth=1.4,
        label=f"Referencia CartPole-v1 ({solved_threshold:.0f})",
    )
    ax_reward.set_title("Hippocampus-RL: Comparativa DQN sin vs con Experience Replay (CartPole-v1)")
    ax_reward.set_ylabel("Recompensa por episodio")
    ax_reward.grid(True, linestyle="--", alpha=0.35)
    ax_reward.legend(loc="best")

    ax_loss.set_xlabel("Episodio")
    ax_loss.set_ylabel("Pérdida TD promedio (MM)")
    ax_loss.grid(True, linestyle="--", alpha=0.35)

    # Eje secundario para la curva de exploración epsilon
    ax_eps = ax_loss.twinx()
    eps_curve = replay_df.groupby("episode", sort=True)["epsilon"].mean()
    eps_line = ax_eps.plot(
        eps_curve.index.to_numpy(dtype=np.int64),
        eps_curve.to_numpy(dtype=np.float64),
        color="#7570b3",
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        label="Epsilon (exploración)",
    )
    ax_eps.set_ylabel("Epsilon (ε)", color="#7570b3")
    ax_eps.tick_params(axis="y", labelcolor="#7570b3")
    ax_eps.set_ylim(0.0, 1.05)

    loss_handles, loss_labels = ax_loss.get_legend_handles_labels()
    ax_loss.legend(
        loss_handles + eps_line,
        loss_labels + [eps_line[0].get_label()],
        loc="upper right",
    )

    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera el gráfico comparativo entre Agente A y Agente B desde los CSV."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("results/baseline_metrics.csv"),
        help="Ruta al CSV de métricas del baseline.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=Path("results/replay_metrics.csv"),
        help="Ruta al CSV de métricas con Experience Replay.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/comparison_curves.png"),
        help="Ruta de salida para la figura PNG.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Tamaño de la ventana de media móvil.",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI para regenerar ``comparison_curves.png``."""
    args = _parse_args()
    baseline_df = load_metrics_csv(args.baseline)
    replay_df = load_metrics_csv(args.replay)
    fig = plot_comparison(
        baseline_df=baseline_df,
        replay_df=replay_df,
        output_path=args.output,
        window=args.window,
    )
    plt.close(fig)
    print(f"Gráfico comparativo guardado en: {args.output}")


if __name__ == "__main__":
    main()
