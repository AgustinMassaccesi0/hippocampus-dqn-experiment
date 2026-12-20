"""Entrenamiento del Agente B (DQN con Experience Replay) en CartPole-v1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from src.agent import DQNAgent, DQNConfig, set_seed
from src.plotting import load_metrics_csv, plot_comparison
from src.replay_buffer import ReplayBuffer


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos para el experimento con replay."""
    parser = argparse.ArgumentParser(
        description="Entrena un agente DQN con Experience Replay en CartPole-v1."
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria principal.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Lista opcional de semillas para ejecutar múltiples corridas reproducibles.",
    )
    parser.add_argument("--episodes", type=int, default=300, help="Número de episodios por semilla.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje de Adam.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Factor de descuento.")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamaño del mini-lote.")
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=10000,
        help="Capacidad máxima del ReplayBuffer circular.",
    )
    parser.add_argument(
        "--min-replay-size",
        type=int,
        default=None,
        help="Mínimo de transiciones antes de entrenar (por defecto igual a --batch-size).",
    )
    parser.add_argument("--epsilon-start", type=float, default=1.0, help="Epsilon inicial.")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="Epsilon mínimo.")
    parser.add_argument(
        "--epsilon-decay",
        type=float,
        default=0.99,
        help="Factor de decaimiento multiplicativo de epsilon por episodio.",
    )
    parser.add_argument(
        "--target-update-freq",
        type=int,
        default=200,
        help="Frecuencia de sincronización de la red objetivo (en pasos de gradiente).",
    )
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[128, 128],
        help="Dimensiones de las capas ocultas del MLP.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directorio donde se guardarán métricas, checkpoint y gráfico.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=20,
        help="Ventana de media móvil para el gráfico comparativo.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Desactiva la generación automática de results/comparison_curves.png.",
    )
    return parser.parse_args()


def _build_summary(rows: list[dict[str, Any]], window: int) -> dict[str, Any]:
    rewards = np.asarray([row["reward"] for row in rows], dtype=np.float64)
    losses = np.asarray([row["avg_loss"] for row in rows], dtype=np.float64)
    tail_size = max(1, min(window, len(rewards)))
    return {
        "num_rows": len(rows),
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std(ddof=0)),
        "reward_max": float(rewards.max()),
        "reward_last_window_mean": float(rewards[-tail_size:].mean()),
        "avg_loss_mean": float(losses.mean()),
        "total_steps": int(sum(row["steps"] for row in rows)),
    }


def _save_metrics(
    rows: list[dict[str, Any]],
    output_dir: Path,
    config: dict[str, Any],
    window: int,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "replay_metrics.csv"
    json_path = output_dir / "replay_metrics.json"

    fieldnames = ["episode", "seed", "reward", "avg_loss", "epsilon", "steps"]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "experiment": "hippocampus_experience_replay",
        "config": config,
        "summary": _build_summary(rows, window=window),
        "episodes": rows,
    }
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2, ensure_ascii=False)

    return csv_path, json_path


def run_single_seed(
    args: argparse.Namespace,
    seed: int,
    min_replay_size: int,
) -> tuple[list[dict[str, Any]], DQNAgent, float]:
    """Ejecuta una corrida completa del agente con Experience Replay para una semilla."""
    set_seed(seed)
    env = gym.make("CartPole-v1")
    try:
        env.action_space.seed(seed)
        state_dim = int(env.observation_space.shape[0])
        action_dim = int(env.action_space.n)

        config = DQNConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=tuple(args.hidden_dims),
            lr=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            target_update_freq=args.target_update_freq,
            device="cpu",
        )
        agent = DQNAgent(config=config, seed=seed)
        replay_buffer = ReplayBuffer(capacity=args.buffer_size, seed=seed)

        rows: list[dict[str, Any]] = []
        best_rolling_reward = -1.0
        best_policy_state: dict[str, Any] | None = None
        best_target_state: dict[str, Any] | None = None
        rolling_window = min(20, args.episodes)

        for episode in range(1, args.episodes + 1):
            state, _ = env.reset(seed=seed + episode)
            episode_reward = 0.0
            episode_losses: list[float] = []
            steps = 0
            episode_done = False

            while not episode_done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                # No truncar el valor bootstrap cuando el episodio llega al límite de pasos.
                replay_buffer.push(
                    state=state,
                    action=action,
                    reward=float(reward),
                    next_state=next_state,
                    done=bool(terminated),
                )

                if replay_buffer.is_ready(min_replay_size):
                    batch = replay_buffer.sample(args.batch_size, device=agent.device)
                    loss = agent.update_from_batch(batch)
                    episode_losses.append(loss)

                episode_reward += float(reward)
                steps += 1
                state = next_state
                episode_done = bool(terminated or truncated)

            current_epsilon = agent.epsilon
            agent.decay_epsilon()
            avg_loss = float(np.mean(episode_losses)) if episode_losses else 0.0

            rows.append(
                {
                    "episode": episode,
                    "seed": seed,
                    "reward": round(episode_reward, 4),
                    "avg_loss": round(avg_loss, 6),
                    "epsilon": round(current_epsilon, 6),
                    "steps": steps,
                }
            )

            if len(rows) >= rolling_window:
                rolling_mean = float(np.mean([r["reward"] for r in rows[-rolling_window:]]))
                if rolling_mean > best_rolling_reward:
                    best_rolling_reward = rolling_mean
                    best_policy_state = {
                        k: v.detach().cpu().clone() for k, v in agent.policy_net.state_dict().items()
                    }
                    best_target_state = {
                        k: v.detach().cpu().clone() for k, v in agent.target_net.state_dict().items()
                    }

        if best_policy_state is not None and best_target_state is not None:
            agent.policy_net.load_state_dict(best_policy_state)
            agent.target_net.load_state_dict(best_target_state)

        return rows, agent, best_rolling_reward
    finally:
        env.close()


def main() -> None:
    """Punto de entrada CLI para entrenar el Agente B (con Experience Replay)."""
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError(f"--episodes debe ser positivo, se recibió {args.episodes}.")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size debe ser positivo, se recibió {args.batch_size}.")
    if args.buffer_size < args.batch_size:
        raise ValueError(
            f"--buffer-size ({args.buffer_size}) debe ser >= --batch-size ({args.batch_size})."
        )

    min_replay_size = args.batch_size if args.min_replay_size is None else args.min_replay_size
    if min_replay_size < args.batch_size:
        raise ValueError(
            f"--min-replay-size ({min_replay_size}) debe ser >= --batch-size ({args.batch_size})."
        )
    if min_replay_size > args.buffer_size:
        raise ValueError(
            f"--min-replay-size ({min_replay_size}) debe ser <= --buffer-size ({args.buffer_size})."
        )

    seeds = args.seeds if args.seeds else [args.seed]
    all_rows: list[dict[str, Any]] = []
    best_agent: DQNAgent | None = None
    best_overall_score = -1.0
    best_seed: int | None = None

    for seed in seeds:
        print(
            f"[Replay | seed={seed}] Iniciando {args.episodes} episodios "
            f"(buffer={args.buffer_size}, batch={args.batch_size})..."
        )
        seed_rows, seed_agent, seed_best_score = run_single_seed(
            args, seed, min_replay_size=min_replay_size
        )
        all_rows.extend(seed_rows)
        if seed_best_score > best_overall_score:
            best_overall_score = seed_best_score
            best_agent = seed_agent
            best_seed = seed
        mean_r = float(np.mean([row["reward"] for row in seed_rows]))
        max_r = float(np.max([row["reward"] for row in seed_rows]))
        print(
            f"[Replay | seed={seed}] Completado | recompensa media={mean_r:.2f} | "
            f"máx={max_r:.1f} | mejor MM-20={seed_best_score:.2f} | updates={seed_agent.update_steps}"
        )

    config_dict = {
        "env": "CartPole-v1",
        "seeds": seeds,
        "episodes": args.episodes,
        "lr": args.lr,
        "gamma": args.gamma,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "min_replay_size": min_replay_size,
        "epsilon_start": args.epsilon_start,
        "epsilon_end": args.epsilon_end,
        "epsilon_decay": args.epsilon_decay,
        "target_update_freq": args.target_update_freq,
        "hidden_dims": args.hidden_dims,
    }
    csv_path, json_path = _save_metrics(
        rows=all_rows,
        output_dir=args.output_dir,
        config=config_dict,
        window=args.window,
    )
    checkpoint_path = args.output_dir / "replay_dqn.pt"
    assert best_agent is not None
    best_agent.save_checkpoint(checkpoint_path)

    print(f"Métricas CSV: {csv_path}")
    print(f"Métricas JSON: {json_path}")
    print(f"Checkpoint (mejor MM-20={best_overall_score:.2f}, seed={best_seed}): {checkpoint_path}")

    baseline_csv = args.output_dir / "baseline_metrics.csv"
    if not args.no_plot and baseline_csv.exists():
        plot_path = args.output_dir / "comparison_curves.png"
        fig = plot_comparison(
            baseline_df=load_metrics_csv(baseline_csv),
            replay_df=load_metrics_csv(csv_path),
            output_path=plot_path,
            window=args.window,
        )
        plt.close(fig)
        print(f"Gráfico comparativo actualizado: {plot_path}")


if __name__ == "__main__":
    main()
