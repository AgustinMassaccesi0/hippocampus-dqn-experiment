"""Buffer circular de Experience Replay inspirado en la consolidación hipocampal."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Transition:
    """Transición individual ``(s, a, r, s', done)`` almacenada en memoria episódica."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


@dataclass(frozen=True)
class TransitionBatch:
    """Mini-lote de transiciones convertido a tensores PyTorch."""

    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor

    def to(self, device: torch.device | str) -> TransitionBatch:
        """Mueve todos los tensores del mini-lote al dispositivo indicado."""
        return TransitionBatch(
            states=self.states.to(device),
            actions=self.actions.to(device),
            rewards=self.rewards.to(device),
            next_states=self.next_states.to(device),
            dones=self.dones.to(device),
        )


class ReplayBuffer:
    """Cola circular FIFO con muestreo uniforme aleatorio sin reemplazo."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity debe ser positiva, se recibió {capacity}.")
        self._capacity = int(capacity)
        self._buffer: deque[Transition] = deque(maxlen=self._capacity)
        self._rng = np.random.default_rng(seed)

    @property
    def capacity(self) -> int:
        """Capacidad máxima de transiciones del buffer."""
        return self._capacity

    def __len__(self) -> int:
        """Cantidad actual de transiciones almacenadas."""
        return len(self._buffer)

    def is_ready(self, batch_size: int) -> bool:
        """Indica si hay suficientes transiciones para muestrear un lote de tamaño dado."""
        return batch_size > 0 and len(self._buffer) >= batch_size

    def clear(self) -> None:
        """Vacía todas las transiciones almacenadas."""
        self._buffer.clear()

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Inserta una transición copiando los arreglos de estado para evitar aliasing."""
        transition = Transition(
            state=np.asarray(state, dtype=np.float32).copy(),
            action=int(action),
            reward=float(reward),
            next_state=np.asarray(next_state, dtype=np.float32).copy(),
            done=bool(done),
        )
        self._buffer.append(transition)

    def sample(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
    ) -> TransitionBatch:
        """Muestrea aleatoriamente ``batch_size`` transiciones sin reemplazo."""
        if batch_size <= 0:
            raise ValueError(f"batch_size debe ser positivo, se recibió {batch_size}.")
        current_size = len(self._buffer)
        if batch_size > current_size:
            raise ValueError(
                f"No se pueden muestrear {batch_size} transiciones con solo {current_size} "
                "almacenadas."
            )

        indices = self._rng.choice(current_size, size=batch_size, replace=False)
        selected = [self._buffer[int(idx)] for idx in indices]

        states = np.asarray([t.state for t in selected], dtype=np.float32)
        actions = np.asarray([t.action for t in selected], dtype=np.int64)
        rewards = np.asarray([t.reward for t in selected], dtype=np.float32)
        next_states = np.asarray([t.next_state for t in selected], dtype=np.float32)
        dones = np.asarray([t.done for t in selected], dtype=np.float32)

        batch = TransitionBatch(
            states=torch.from_numpy(states),
            actions=torch.from_numpy(actions),
            rewards=torch.from_numpy(rewards),
            next_states=torch.from_numpy(next_states),
            dones=torch.from_numpy(dones),
        )
        return batch.to(device)
