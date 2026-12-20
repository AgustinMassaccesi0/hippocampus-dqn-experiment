"""Arquitectura de red neuronal Q (MLP configurable) para DQN."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class DQNNetwork(nn.Module):
    """Perceptrón multicapa (MLP) que estima valores Q(s, a) para acciones discretas."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        if state_dim <= 0:
            raise ValueError(f"state_dim debe ser positivo, se recibió {state_dim}.")
        if action_dim <= 0:
            raise ValueError(f"action_dim debe ser positivo, se recibió {action_dim}.")

        hidden_dims_tuple = tuple(int(dim) for dim in hidden_dims)
        for dim in hidden_dims_tuple:
            if dim <= 0:
                raise ValueError(f"Cada dimensión oculta debe ser positiva, se recibió {dim}.")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims_tuple

        layers: list[nn.Module] = []
        in_features = state_dim
        for hidden_dim in hidden_dims_tuple:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU())
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Devuelve los valores Q con forma ``(batch_size, action_dim)``."""
        if state.ndim == 1:
            return self.network(state.unsqueeze(0))
        return self.network(state)
