"""Agente Deep Q-Network (DQN) compatible con entrenamiento online y con Experience Replay."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from src.model import DQNNetwork
from src.replay_buffer import TransitionBatch


def set_seed(seed: int) -> None:
    """Fija semillas globales en Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class DQNConfig:
    """Hiperparámetros del agente DQN compartidos por las variantes A y B."""

    state_dim: int
    action_dim: int
    hidden_dims: tuple[int, ...] = (128, 128)
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.99
    target_update_freq: int = 200
    grad_clip_norm: float = 10.0
    device: str = "cpu"


class DQNAgent:
    """Implementa política epsilon-greedy y actualización Q con red objetivo."""

    def __init__(self, config: DQNConfig, seed: int = 42) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._rng = np.random.default_rng(seed)

        self.policy_net = DQNNetwork(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dims=config.hidden_dims,
        ).to(self.device)
        self.target_net = DQNNetwork(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dims=config.hidden_dims,
        ).to(self.device)
        self.sync_target_network()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.epsilon = float(config.epsilon_start)
        self.update_steps = 0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Selecciona una acción mediante política epsilon-greedy."""
        if not evaluate and float(self._rng.random()) < self.epsilon:
            return int(self._rng.integers(0, self.config.action_dim))

        state_array = np.asarray(state, dtype=np.float32)
        state_tensor = torch.from_numpy(state_array).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def update_from_batch(self, batch: TransitionBatch) -> float:
        """Ejecuta un paso de gradiente DQN sobre un mini-lote de transiciones."""
        batch = batch.to(self.device)

        current_q = self.policy_net(batch.states).gather(
            dim=1,
            index=batch.actions.unsqueeze(1),
        ).squeeze(1)

        with torch.no_grad():
            next_q_max = self.target_net(batch.next_states).max(dim=1).values
            target_q = batch.rewards + self.config.gamma * (1.0 - batch.dones) * next_q_max

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(
                self.policy_net.parameters(),
                max_norm=self.config.grad_clip_norm,
            )
        self.optimizer.step()

        self.update_steps += 1
        if (
            self.config.target_update_freq > 0
            and self.update_steps % self.config.target_update_freq == 0
        ):
            self.sync_target_network()

        return float(loss.item())

    def update_online(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> float:
        """Actualiza usando únicamente la transición más reciente (Agente A sin replay)."""
        state_arr = np.asarray(state, dtype=np.float32).reshape(1, -1)
        next_state_arr = np.asarray(next_state, dtype=np.float32).reshape(1, -1)
        batch = TransitionBatch(
            states=torch.from_numpy(state_arr),
            actions=torch.tensor([int(action)], dtype=torch.int64),
            rewards=torch.tensor([float(reward)], dtype=torch.float32),
            next_states=torch.from_numpy(next_state_arr),
            dones=torch.tensor([float(bool(done))], dtype=torch.float32),
        )
        return self.update_from_batch(batch)

    def decay_epsilon(self) -> float:
        """Reduce epsilon multiplicativamente respetando ``epsilon_end``."""
        self.epsilon = max(
            float(self.config.epsilon_end),
            self.epsilon * float(self.config.epsilon_decay),
        )
        return self.epsilon

    def sync_target_network(self) -> None:
        """Copia los pesos de la red de política hacia la red objetivo."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save_checkpoint(self, path: Path | str) -> None:
        """Guarda pesos de redes, optimizador, configuración y progreso."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "config": asdict(self.config),
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "update_steps": self.update_steps,
        }
        torch.save(checkpoint, output_path)

    def load_checkpoint(self, path: Path | str) -> None:
        """Carga un checkpoint previamente guardado por ``save_checkpoint``."""
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = float(checkpoint["epsilon"])
        self.update_steps = int(checkpoint["update_steps"])
