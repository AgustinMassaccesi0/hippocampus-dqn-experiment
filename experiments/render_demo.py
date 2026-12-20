"""Demo visual comparativa: Agente A (Baseline) vs Agente B (Experience Replay) en CartPole-v1."""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.agent import DQNAgent, DQNConfig

PANEL_WIDTH = 440
PANEL_HEIGHT = 280
HEADER_HEIGHT = 60
FOOTER_HEIGHT = 32
DIVIDER_WIDTH = 2
MAX_STEPS = 500

COLOR_BASELINE = "#d95f02"
COLOR_REPLAY = "#1b9e77"
COLOR_HEADER_BG = "#1e232a"
COLOR_FOOTER_BG = "#151920"
COLOR_PROGRESS_BG = "#2f3640"
COLOR_DIVIDER = "#3a424d"
COLOR_TEXT = "#f5f7fa"
COLOR_SUBTEXT = "#c7d0dc"
COLOR_WARN = "#f59e0b"
COLOR_DANGER = "#ef4444"
COLOR_OK = "#22c55e"


@dataclass
class FrameState:
    """Instantánea visual y de telemetría para un cuadro de la animación."""

    rgb: np.ndarray
    step: int
    attempt: int
    cart_pos: float
    pole_angle_deg: float
    action: int | None
    falling: bool = False
    ended: bool = False
    end_reason: str = ""
    end_steps: int = 0
    completed_attempts: int = 0
    avg_steps: float | None = None
    is_final_summary: bool = False
    summary_title: str = ""
    summary_subtitle: str = ""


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


def _format_end_reason(
    cart_pos: float,
    pole_angle_deg: float,
    terminated: bool,
    truncated: bool,
) -> str:
    """Determina el motivo legible de finalización de un episodio en CartPole-v1."""
    if truncated and not terminated:
        return f"¡RESUELTO! ({MAX_STEPS}/{MAX_STEPS})"
    if abs(pole_angle_deg) >= 12.0:
        return "CAÍDA (|ángulo| > 12°)"
    if abs(cart_pos) >= 2.4:
        return "FUERA DE PISTA (|x| > 2.4)"
    if abs(pole_angle_deg) / 12.0 >= abs(cart_pos) / 2.4:
        return "CAÍDA (|ángulo| > 12°)"
    return "FUERA DE PISTA (|x| > 2.4)"


def record_single_episode(
    agent: DQNAgent,
    seed: int,
    attempt: int = 1,
    frame_skip: int = 2,
    completed_before: list[int] | None = None,
) -> tuple[list[FrameState], int, str]:
    """Ejecuta un episodio determinista y captura cuadros submuestreados + telemetría."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    prior = list(completed_before) if completed_before else []
    prior_mean = float(np.mean(prior)) if prior else None
    try:
        obs, _ = env.reset(seed=seed)
        frame = env.render()
        if frame is None:
            raise RuntimeError("CartPole-v1 no devolvió un frame RGB en render_mode='rgb_array'.")

        cart_pos = float(obs[0])
        pole_angle_deg = float(np.degrees(obs[2]))
        states: list[FrameState] = [
            FrameState(
                rgb=frame,
                step=0,
                attempt=attempt,
                cart_pos=cart_pos,
                pole_angle_deg=pole_angle_deg,
                action=None,
                completed_attempts=len(prior),
                avg_steps=prior_mean,
            )
        ]

        steps = 0
        done = False
        end_reason = ""
        last_frame = frame
        last_action: int | None = None
        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            last_action = int(action)
            cart_pos = float(obs[0])
            pole_angle_deg = float(np.degrees(obs[2]))
            done = bool(terminated or truncated)
            frame = env.render()
            if frame is not None:
                last_frame = frame

            if done:
                end_reason = _format_end_reason(
                    cart_pos=cart_pos,
                    pole_angle_deg=pole_angle_deg,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
                updated_history = prior + [steps]

                if terminated:
                    # Continúa simulando la física para mostrar la caída completa del poste (~90°)
                    # manteniendo congelado el conteo oficial de pasos.
                    states.append(
                        FrameState(
                            rgb=last_frame,
                            step=steps,
                            attempt=attempt,
                            cart_pos=cart_pos,
                            pole_angle_deg=pole_angle_deg,
                            action=last_action,
                            falling=True,
                            ended=False,
                            completed_attempts=len(prior),
                            avg_steps=prior_mean,
                        )
                    )
                    fall_pos = cart_pos
                    fall_deg = pole_angle_deg
                    prev_log_level = gym.logger.min_level
                    prev_force_mag = env.unwrapped.force_mag
                    gym.logger.min_level = gym.logger.ERROR
                    env.unwrapped.force_mag = 0.0
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            for extra in range(1, 31):
                                fall_obs, _, _, _, _ = env.step(0)
                                fall_pos = float(fall_obs[0])
                                fall_deg = float(np.degrees(fall_obs[2]))
                                fall_frame = env.render()
                                if fall_frame is not None:
                                    last_frame = fall_frame
                                hit_floor = abs(fall_deg) >= 85.0 or abs(fall_pos) >= 3.2
                                if extra % max(1, frame_skip) == 0 and not hit_floor:
                                    states.append(
                                        FrameState(
                                            rgb=last_frame,
                                            step=steps,
                                            attempt=attempt,
                                            cart_pos=fall_pos,
                                            pole_angle_deg=fall_deg,
                                            action=None,
                                            falling=True,
                                            ended=False,
                                            completed_attempts=len(prior),
                                            avg_steps=prior_mean,
                                        )
                                    )
                                if hit_floor:
                                    break
                    finally:
                        env.unwrapped.force_mag = prev_force_mag
                        gym.logger.min_level = prev_log_level

                    states.append(
                        FrameState(
                            rgb=last_frame,
                            step=steps,
                            attempt=attempt,
                            cart_pos=fall_pos,
                            pole_angle_deg=fall_deg,
                            action=None,
                            falling=True,
                            ended=True,
                            end_reason=end_reason,
                            end_steps=steps,
                            completed_attempts=len(updated_history),
                            avg_steps=float(np.mean(updated_history)),
                        )
                    )
                else:
                    states.append(
                        FrameState(
                            rgb=last_frame,
                            step=steps,
                            attempt=attempt,
                            cart_pos=cart_pos,
                            pole_angle_deg=pole_angle_deg,
                            action=last_action,
                            ended=True,
                            end_reason=end_reason,
                            end_steps=steps,
                            completed_attempts=len(updated_history),
                            avg_steps=float(np.mean(updated_history)),
                        )
                    )
            elif steps % max(1, frame_skip) == 0:
                states.append(
                    FrameState(
                        rgb=last_frame,
                        step=steps,
                        attempt=attempt,
                        cart_pos=cart_pos,
                        pole_angle_deg=pole_angle_deg,
                        action=last_action,
                        completed_attempts=len(prior),
                        avg_steps=prior_mean,
                    )
                )

        return states, steps, end_reason
    finally:
        env.close()


def record_multi_attempt_timeline(
    agent: DQNAgent,
    base_seed: int,
    target_length: int,
    frame_skip: int = 2,
    pause_frames: int = 15,
) -> tuple[list[FrameState], list[int], list[str]]:
    """Encadena intentos consecutivos hasta cubrir ``target_length`` cuadros."""
    timeline: list[FrameState] = []
    attempt_steps: list[int] = []
    attempt_reasons: list[str] = []
    attempt = 1

    while len(timeline) < target_length:
        ep_states, steps, reason = record_single_episode(
            agent=agent,
            seed=base_seed + (attempt - 1),
            attempt=attempt,
            frame_skip=frame_skip,
            completed_before=attempt_steps,
        )
        attempt_steps.append(steps)
        attempt_reasons.append(reason)
        timeline.extend(ep_states)

        if len(timeline) < target_length:
            hold_state = ep_states[-1]
            for _ in range(pause_frames):
                if len(timeline) >= target_length:
                    break
                timeline.append(hold_state)
        attempt += 1

    if len(timeline) > target_length:
        timeline = timeline[:target_length]
    return timeline, attempt_steps, attempt_reasons


def _draw_centered_badge(
    panel: Image.Image,
    title: str,
    subtitle: str,
    accent_color: str,
    font_title: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_sub: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    """Atenúa ligeramente el panel y dibuja una tarjeta centrada con título y subtítulo."""
    overlay = Image.new("RGBA", panel.size, (16, 20, 26, 145))
    panel = Image.alpha_composite(panel, overlay)
    draw = ImageDraw.Draw(panel)

    t_box = draw.textbbox((0, 0), title, font=font_title)
    t_w, t_h = t_box[2] - t_box[0], t_box[3] - t_box[1]

    s_w, s_h, gap = 0, 0, 0
    s_box = (0, 0, 0, 0)
    if subtitle:
        s_box = draw.textbbox((0, 0), subtitle, font=font_sub)
        s_w, s_h = s_box[2] - s_box[0], s_box[3] - s_box[1]
        gap = 6

    pad_x, pad_y = 20, 12
    box_w = max(t_w, s_w) + pad_x * 2
    box_h = t_h + gap + s_h + pad_y * 2
    x0 = (PANEL_WIDTH - box_w) // 2
    y0 = (PANEL_HEIGHT - box_h) // 2

    draw.rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=10,
        fill=(20, 24, 32, 232),
        outline=accent_color,
        width=2,
    )
    tx = x0 + (box_w - t_w) // 2
    ty = y0 + pad_y - t_box[1]
    draw.text((tx, ty), title, fill=COLOR_TEXT, font=font_title)

    if subtitle:
        sx = x0 + (box_w - s_w) // 2
        sy = y0 + pad_y + t_h + gap - s_box[1]
        draw.text((sx, sy), subtitle, fill=COLOR_SUBTEXT, font=font_sub)

    return panel


def _render_panel_block(
    title: str,
    state: FrameState,
    accent_color: str,
    show_multi_stats: bool,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    """Renderiza un bloque completo (encabezado + simulación + pie de telemetría)."""
    total_h = HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT
    block = Image.new("RGB", (PANEL_WIDTH, total_h), COLOR_HEADER_BG)
    draw = ImageDraw.Draw(block)

    # Barra de acento superior
    draw.rectangle([0, 0, PANEL_WIDTH, 4], fill=accent_color)

    # Título y número de intento
    draw.text((12, 9), title, fill=COLOR_TEXT, font=fonts["title"])
    attempt_label = f"Intento #{state.attempt}"
    a_box = draw.textbbox((0, 0), attempt_label, font=fonts["small_bold"])
    a_w = a_box[2] - a_box[0]
    draw.rounded_rectangle(
        [PANEL_WIDTH - a_w - 22, 10, PANEL_WIDTH - 10, 28],
        radius=5,
        fill=COLOR_PROGRESS_BG,
    )
    draw.text((PANEL_WIDTH - a_w - 16, 11), attempt_label, fill=COLOR_TEXT, font=fonts["small_bold"])

    # Contador de pasos y media acumulada (en modo multi-intento)
    step_text = f"Paso: {state.step} / {MAX_STEPS}"
    if show_multi_stats and state.completed_attempts > 0 and state.avg_steps is not None:
        step_text += f"  |  Caídas: {state.completed_attempts} (media {state.avg_steps:.1f})"
    draw.text((12, 30), step_text, fill=COLOR_SUBTEXT, font=fonts["step"])

    # Barra de progreso hacia 500 pasos
    bar_y0, bar_y1 = HEADER_HEIGHT - 8, HEADER_HEIGHT - 3
    bar_x0, bar_x1 = 12, PANEL_WIDTH - 12
    draw.rectangle([bar_x0, bar_y0, bar_x1, bar_y1], fill=COLOR_PROGRESS_BG)
    frac = max(0.0, min(1.0, state.step / MAX_STEPS))
    fill_x1 = bar_x0 + int((bar_x1 - bar_x0) * frac)
    if fill_x1 > bar_x0:
        draw.rectangle([bar_x0, bar_y0, fill_x1, bar_y1], fill=accent_color)

    # Imagen de CartPole
    panel = Image.fromarray(state.rgb).convert("RGBA").resize(
        (PANEL_WIDTH, PANEL_HEIGHT),
        Image.Resampling.LANCZOS,
    )
    if state.is_final_summary:
        badge_color = COLOR_OK if "RESUELTO" in state.summary_title else accent_color
        panel = _draw_centered_badge(
            panel=panel,
            title=state.summary_title,
            subtitle=state.summary_subtitle,
            accent_color=badge_color,
            font_title=fonts["badge"],
            font_sub=fonts["badge_sub"],
        )
    elif state.ended:
        short_tag = (
            f"¡RESUELTO! · {state.end_steps}/{MAX_STEPS}"
            if "RESUELTO" in state.end_reason
            else f"{state.end_reason.split(' (')[0]} · {state.end_steps} pasos"
        )
        detail = ""
        if "(" in state.end_reason and ")" in state.end_reason and "RESUELTO" not in state.end_reason:
            detail = state.end_reason.split("(", 1)[1].rstrip(")")
        badge_color = COLOR_OK if "RESUELTO" in state.end_reason else accent_color
        panel = _draw_centered_badge(
            panel=panel,
            title=short_tag,
            subtitle=detail,
            accent_color=badge_color,
            font_title=fonts["badge"],
            font_sub=fonts["badge_sub"],
        )

    block.paste(panel.convert("RGB"), (0, HEADER_HEIGHT))

    # Pie con telemetría en vivo
    footer_y0 = HEADER_HEIGHT + PANEL_HEIGHT
    draw.rectangle([0, footer_y0, PANEL_WIDTH, total_h], fill=COLOR_FOOTER_BG)
    draw.line([0, footer_y0, PANEL_WIDTH, footer_y0], fill=COLOR_DIVIDER, width=1)

    if state.action == 0:
        action_str = "← Izq"
    elif state.action == 1:
        action_str = "→ Der"
    else:
        action_str = "—"

    if state.falling or abs(state.pole_angle_deg) >= 12.0:
        angle_color = COLOR_DANGER
    elif abs(state.pole_angle_deg) >= 9.0:
        angle_color = COLOR_WARN
    else:
        angle_color = COLOR_SUBTEXT

    if abs(state.cart_pos) >= 2.4:
        pos_color = COLOR_DANGER
    elif abs(state.cart_pos) >= 1.8:
        pos_color = COLOR_WARN
    else:
        pos_color = COLOR_SUBTEXT

    angle_text = f"Ángulo: {state.pole_angle_deg:+5.1f}° / ±12°"
    pos_text = f"Pos: {state.cart_pos:+5.2f} / ±2.4"
    act_text = f"Acción: {action_str}"

    fy = footer_y0 + 8
    draw.text((12, fy), angle_text, fill=angle_color, font=fonts["footer"])
    draw.text((168, fy), "|", fill=COLOR_DIVIDER, font=fonts["footer"])
    draw.text((180, fy), pos_text, fill=pos_color, font=fonts["footer"])
    draw.text((314, fy), "|", fill=COLOR_DIVIDER, font=fonts["footer"])
    draw.text((326, fy), act_text, fill=COLOR_TEXT, font=fonts["footer"])

    return block


def compose_comparison_gif(
    baseline_timeline: list[FrameState],
    baseline_attempts: list[int],
    replay_timeline: list[FrameState],
    replay_steps: int,
    replay_reason: str,
    output_path: Path,
    fps: int = 25,
) -> Path:
    """Compone y guarda un GIF animado lado a lado con HUD y resumen final."""
    total_frames = max(len(baseline_timeline), len(replay_timeline))
    canvas_w = PANEL_WIDTH * 2 + DIVIDER_WIDTH
    canvas_h = HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT

    fonts = {
        "title": _load_font(14, bold=True),
        "small_bold": _load_font(11, bold=True),
        "step": _load_font(12, bold=False),
        "footer": _load_font(12, bold=False),
        "badge": _load_font(16, bold=True),
        "badge_sub": _load_font(12, bold=False),
    }

    # Cuadro final de resumen mantenido 2000 ms
    b_last = baseline_timeline[-1]
    r_last = replay_timeline[-1]
    b_avg = float(np.mean(baseline_attempts)) if baseline_attempts else 0.0
    b_summary = FrameState(
        rgb=b_last.rgb,
        step=b_last.step,
        attempt=b_last.attempt,
        cart_pos=b_last.cart_pos,
        pole_angle_deg=b_last.pole_angle_deg,
        action=b_last.action,
        ended=True,
        completed_attempts=len(baseline_attempts),
        avg_steps=b_avg,
        is_final_summary=True,
        summary_title=f"FIN: {len(baseline_attempts)} intentos",
        summary_subtitle=f"Media: {b_avg:.1f} pasos  (máx {max(baseline_attempts) if baseline_attempts else 0})",
    )
    r_summary = FrameState(
        rgb=r_last.rgb,
        step=replay_steps,
        attempt=1,
        cart_pos=r_last.cart_pos,
        pole_angle_deg=r_last.pole_angle_deg,
        action=r_last.action,
        ended=True,
        is_final_summary=True,
        summary_title=(
            f"¡RESUELTO! ({replay_steps}/{MAX_STEPS})"
            if "RESUELTO" in replay_reason
            else f"{replay_steps} / {MAX_STEPS} pasos"
        ),
        summary_subtitle=replay_reason if "RESUELTO" not in replay_reason else "Máximo alcanzado en 1 intento",
    )

    composed: list[Image.Image] = []
    for idx in range(total_frames):
        b_state = baseline_timeline[min(idx, len(baseline_timeline) - 1)]
        r_state = replay_timeline[min(idx, len(replay_timeline) - 1)]
        left_block = _render_panel_block(
            title="Agente A: Baseline (sin Replay)",
            state=b_state,
            accent_color=COLOR_BASELINE,
            show_multi_stats=True,
            fonts=fonts,
        )
        right_block = _render_panel_block(
            title="Agente B: Hippocampus (con Replay)",
            state=r_state,
            accent_color=COLOR_REPLAY,
            show_multi_stats=False,
            fonts=fonts,
        )
        canvas = Image.new("RGB", (canvas_w, canvas_h), COLOR_HEADER_BG)
        canvas.paste(left_block, (0, 0))
        canvas.paste(right_block, (PANEL_WIDTH + DIVIDER_WIDTH, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(
            [PANEL_WIDTH, 0, PANEL_WIDTH + DIVIDER_WIDTH - 1, canvas_h],
            fill=COLOR_DIVIDER,
        )
        composed.append(canvas)

    # Añadir cuadro de resumen final
    left_end = _render_panel_block(
        title="Agente A: Baseline (sin Replay)",
        state=b_summary,
        accent_color=COLOR_BASELINE,
        show_multi_stats=True,
        fonts=fonts,
    )
    right_end = _render_panel_block(
        title="Agente B: Hippocampus (con Replay)",
        state=r_summary,
        accent_color=COLOR_REPLAY,
        show_multi_stats=False,
        fonts=fonts,
    )
    end_canvas = Image.new("RGB", (canvas_w, canvas_h), COLOR_HEADER_BG)
    end_canvas.paste(left_end, (0, 0))
    end_canvas.paste(right_end, (PANEL_WIDTH + DIVIDER_WIDTH, 0))
    ImageDraw.Draw(end_canvas).rectangle(
        [PANEL_WIDTH, 0, PANEL_WIDTH + DIVIDER_WIDTH - 1, canvas_h],
        fill=COLOR_DIVIDER,
    )
    composed.append(end_canvas)

    frame_duration_ms = max(20, int(1000 / max(1, fps)))
    durations = [frame_duration_ms] * len(composed)
    durations[-1] = 2000

    # Cuantización adaptativa para un GIF nítido y liviano
    quantized = [
        img.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for img in composed
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        output_path,
        save_all=True,
        append_images=quantized[1:],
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
                done = bool(terminated or truncated)
            reason = _format_end_reason(
                cart_pos=float(obs[0]),
                pole_angle_deg=float(np.degrees(obs[2])),
                terminated=bool(terminated),
                truncated=bool(truncated),
            )
            print(f"  -> {name} finalizó en {steps} pasos ({reason}).")
        finally:
            env.close()


def parse_args() -> argparse.Namespace:
    """Parsea los argumentos CLI del script de demostración visual."""
    parser = argparse.ArgumentParser(
        description="Genera un GIF comparativo lado a lado con HUD o ejecuta una demo en vivo."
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
    parser.add_argument("--seed", type=int, default=42, help="Semilla inicial de evaluación.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "agent_comparison.gif",
        help="Ruta de salida para el GIF animado.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=25,
        help="Cuadros por segundo del GIF (25 fps × frame-skip 2 ≈ velocidad real 1×).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="Guardar 1 cuadro cada N pasos de simulación (siempre conserva inicio y fin).",
    )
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

    replay_timeline, replay_steps, replay_reason = record_single_episode(
        agent=replay_agent,
        seed=args.seed,
        attempt=1,
        frame_skip=args.frame_skip,
    )
    pause_frames = max(6, int(0.45 * max(1, args.fps)))
    baseline_timeline, baseline_attempts, _ = record_multi_attempt_timeline(
        agent=baseline_agent,
        base_seed=args.seed,
        target_length=len(replay_timeline),
        frame_skip=args.frame_skip,
        pause_frames=pause_frames,
    )
    output = compose_comparison_gif(
        baseline_timeline=baseline_timeline,
        baseline_attempts=baseline_attempts,
        replay_timeline=replay_timeline,
        replay_steps=replay_steps,
        replay_reason=replay_reason,
        output_path=args.output,
        fps=args.fps,
    )
    size_kb = output.stat().st_size / 1024.0
    print(f"GIF comparativo generado en: {output} ({size_kb:.1f} KB)")
    print(
        f"  Agente A (Baseline): {len(baseline_attempts)} intentos "
        f"(media {float(np.mean(baseline_attempts)):.1f} pasos, {baseline_attempts})"
    )
    print(f"  Agente B (Replay):   {replay_steps}/{MAX_STEPS} pasos ({replay_reason})")


if __name__ == "__main__":
    main()
