"""Demo visual comparativa: Agente A (Baseline) vs Agente B (Experience Replay) en CartPole-v1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.agent import DQNAgent, DQNConfig

PANEL_WIDTH = 420
PANEL_HEIGHT = 280
HEADER_HEIGHT = 48
DIVIDER_WIDTH = 2

COLOR_BASELINE = "#d95f02"
COLOR_REPLAY = "#1b9e77"
COLOR_HEADER_BG = "#1e232a"
COLOR_DIVIDER = "#3a424d"
COLOR_TEXT = "#f5f7fa"
COLOR_SUBTEXT = "#c7d0dc"


def load_agent(checkpoint_path: Path) -> DQNAgent:
    """Instancia un DQNAgent y carga los pesos desde un checkpoint .pt."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No se encontró el checkpoint: {checkpoint_path}. "
            "Ejecuta primero el entrenamiento correspondiente."
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config_dict = dict(checkpoint["config"])
    config_dict["device"] = "cpu"
    agent = DQNAgent(DQNConfig(**config_dict))
    agent.load_checkpoint(checkpoint_path)
    return agent


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Carga una fuente TrueType legible con fallback a la fuente por defecto de PIL."""
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def record_episode(agent: DQNAgent, seed: int) -> tuple[list[np.ndarray], int]:
    """Ejecuta un episodio determinista y retorna la lista de frames RGB y pasos totales."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=seed)
        frame = env.render()
        if frame is None:
            raise RuntimeError("CartPole-v1 no devolvió un frame RGB en render_mode='rgb_array'.")
        frames: list[np.ndarray] = [frame]
        steps = 0
        done = False
        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            done = terminated or truncated
        return frames, steps
    finally:
        env.close()


def _prepare_panel(
    raw_frame: np.ndarray,
    finished: bool,
    final_steps: int,
    accent_color: str,
    font_badge: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    """Redimensiona un cuadro de CartPole y aplica atenuación + cartel si el episodio terminó."""
    panel = Image.fromarray(raw_frame).convert("RGBA").resize(
        (PANEL_WIDTH, PANEL_HEIGHT),
        Image.Resampling.LANCZOS,
    )
    if finished:
        overlay = Image.new("RGBA", (PANEL_WIDTH, PANEL_HEIGHT), (20, 24, 30, 130))
        panel = Image.alpha_composite(panel, overlay)

        draw = ImageDraw.Draw(panel)
        label = f"FIN ({final_steps} pasos)"
        bbox = draw.textbbox((0, 0), label, font=font_badge)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_x, pad_y = 18, 10
        box_w = text_w + pad_x * 2
        box_h = text_h + pad_y * 2
        x0 = (PANEL_WIDTH - box_w) // 2
        y0 = (PANEL_HEIGHT - box_h) // 2
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=8,
            fill=(24, 28, 36, 225),
            outline=accent_color,
            width=2,
        )
        draw.text(
            (x0 + pad_x, y0 + pad_y - bbox[1]),
            label,
            fill=COLOR_TEXT,
            font=font_badge,
        )
    return panel.convert("RGB")


def compose_comparison_gif(
    baseline_frames: list[np.ndarray],
    baseline_steps: int,
    replay_frames: list[np.ndarray],
    replay_steps: int,
    output_path: Path,
    fps: int = 30,
) -> Path:
    """Compone y guarda un GIF animado lado a lado comparando ambos agentes."""
    total_frames = max(len(baseline_frames), len(replay_frames))
    canvas_w = PANEL_WIDTH * 2 + DIVIDER_WIDTH
    canvas_h = HEADER_HEIGHT + PANEL_HEIGHT

    font_title = _load_font(14, bold=True)
    font_step = _load_font(13, bold=False)
    font_badge = _load_font(18, bold=True)

    composed: list[Image.Image] = []
    for idx in range(total_frames):
        canvas = Image.new("RGB", (canvas_w, canvas_h), COLOR_HEADER_BG)
        draw = ImageDraw.Draw(canvas)

        b_idx = min(idx, len(baseline_frames) - 1)
        r_idx = min(idx, len(replay_frames) - 1)
        b_finished = idx >= len(baseline_frames) - 1
        r_finished = idx >= len(replay_frames) - 1
        b_step_display = min(idx, baseline_steps)
        r_step_display = min(idx, replay_steps)

        # Barras de acento superior
        draw.rectangle([0, 0, PANEL_WIDTH, 4], fill=COLOR_BASELINE)
        draw.rectangle([PANEL_WIDTH + DIVIDER_WIDTH, 0, canvas_w, 4], fill=COLOR_REPLAY)

        # Encabezado izquierdo (Agente A)
        draw.text((12, 10), "Agente A: Baseline (sin Replay)", fill=COLOR_TEXT, font=font_title)
        draw.text((12, 28), f"Paso: {b_step_display}", fill=COLOR_SUBTEXT, font=font_step)

        # Encabezado derecho (Agente B)
        rx = PANEL_WIDTH + DIVIDER_WIDTH + 12
        draw.text((rx, 10), "Agente B: Hippocampus (con Replay)", fill=COLOR_TEXT, font=font_title)
        draw.text((rx, 28), f"Paso: {r_step_display}", fill=COLOR_SUBTEXT, font=font_step)

        # Paneles de simulación
        left_panel = _prepare_panel(
            baseline_frames[b_idx],
            finished=b_finished,
            final_steps=baseline_steps,
            accent_color=COLOR_BASELINE,
            font_badge=font_badge,
        )
        right_panel = _prepare_panel(
            replay_frames[r_idx],
            finished=r_finished,
            final_steps=replay_steps,
            accent_color=COLOR_REPLAY,
            font_badge=font_badge,
        )

        canvas.paste(left_panel, (0, HEADER_HEIGHT))
        canvas.paste(right_panel, (PANEL_WIDTH + DIVIDER_WIDTH, HEADER_HEIGHT))

        # Divisor vertical central
        draw.rectangle(
            [PANEL_WIDTH, 0, PANEL_WIDTH + DIVIDER_WIDTH - 1, canvas_h],
            fill=COLOR_DIVIDER,
        )

        composed.append(canvas)

    frame_duration_ms = max(20, int(1000 / max(1, fps)))
    durations = [frame_duration_ms] * len(composed)
    durations[-1] = 1500

    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed[0].save(
        output_path,
        save_all=True,
        append_images=composed[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return output_path


def run_live_demo(baseline_agent: DQNAgent, replay_agent: DQNAgent, seed: int) -> None:
    """Ejecuta ambos agentes secuencialmente en una ventana gráfica en vivo."""
    for name, agent in [
        ("Agente A: Baseline (sin Replay)", baseline_agent),
        ("Agente B: Hippocampus (con Replay)", replay_agent),
    ]:
        print(f"Iniciando demo en vivo: {name} (seed={seed})...")
        env = gym.make("CartPole-v1", render_mode="human")
        try:
            obs, _ = env.reset(seed=seed)
            steps = 0
            done = False
            while not done:
                action = agent.select_action(obs, evaluate=True)
                obs, _, terminated, truncated, _ = env.step(action)
                steps += 1
                done = terminated or truncated
            print(f"  -> {name} finalizó en {steps} pasos.")
        finally:
            env.close()


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos CLI del script de demostración visual."""
    parser = argparse.ArgumentParser(
        description="Genera un GIF comparativo lado a lado o ejecuta una demo en vivo en CartPole-v1."
    )
    parser.add_argument(
        "--baseline-ckpt",
        type=Path,
        default=PROJECT_ROOT / "results" / "baseline_dqn.pt",
        help="Ruta al checkpoint del Agente A (Baseline).",
    )
    parser.add_argument(
        "--replay-ckpt",
        type=Path,
        default=PROJECT_ROOT / "results" / "replay_dqn.pt",
        help="Ruta al checkpoint del Agente B (Experience Replay).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semilla del episodio de evaluación.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "agent_comparison.gif",
        help="Ruta de salida para el GIF animado.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Cuadros por segundo del GIF.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Ejecuta primero el Agente A y luego el Agente B en una ventana en vivo.",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI."""
    args = parse_args()
    baseline_agent = load_agent(args.baseline_ckpt)
    replay_agent = load_agent(args.replay_ckpt)

    if args.live:
        run_live_demo(baseline_agent, replay_agent, seed=args.seed)
        return

    baseline_frames, baseline_steps = record_episode(baseline_agent, seed=args.seed)
    replay_frames, replay_steps = record_episode(replay_agent, seed=args.seed)
    output = compose_comparison_gif(
        baseline_frames=baseline_frames,
        baseline_steps=baseline_steps,
        replay_frames=replay_frames,
        replay_steps=replay_steps,
        output_path=args.output,
        fps=args.fps,
    )
    size_kb = output.stat().st_size / 1024.0
    print(f"GIF comparativo generado en: {output} ({size_kb:.1f} KB)")
    print(f"  Agente A (Baseline): {baseline_steps} pasos | Agente B (Replay): {replay_steps} pasos")


if __name__ == "__main__":
    main()
