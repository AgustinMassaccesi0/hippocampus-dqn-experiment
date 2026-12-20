"""Tests unitarios para el buffer circular de Experience Replay."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.replay_buffer import ReplayBuffer, TransitionBatch


def test_invalid_capacity_raises() -> None:
    """Verifica que capacidades no positivas lancen ValueError."""
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=-5)


def test_push_and_circular_capacity() -> None:
    """Verifica el límite circular y el descarte FIFO de las transiciones más antiguas."""
    buffer = ReplayBuffer(capacity=3, seed=7)
    assert buffer.capacity == 3
    assert len(buffer) == 0

    for idx in range(5):
        state = np.array([float(idx), 0.0, 0.0, 0.0], dtype=np.float32)
        next_state = state + 1.0
        buffer.push(state, action=idx % 2, reward=float(idx), next_state=next_state, done=idx == 4)

    assert len(buffer) == 3
    batch = buffer.sample(batch_size=3)
    retained_ids = set(batch.states[:, 0].tolist())
    assert retained_ids == {2.0, 3.0, 4.0}


def test_is_ready() -> None:
    """Verifica que is_ready refleje correctamente el mínimo requerido para samplear."""
    buffer = ReplayBuffer(capacity=10, seed=1)
    state = np.zeros(4, dtype=np.float32)
    assert not buffer.is_ready(2)
    assert not buffer.is_ready(0)

    buffer.push(state, 0, 1.0, state, False)
    assert not buffer.is_ready(2)

    buffer.push(state, 1, 1.0, state, True)
    assert buffer.is_ready(2)
    assert not buffer.is_ready(3)


def test_sample_shapes_and_dtypes() -> None:
    """Verifica que sample devuelva un TransitionBatch con formas y dtypes correctos."""
    buffer = ReplayBuffer(capacity=10, seed=42)
    for idx in range(6):
        state = np.array([idx, idx + 0.1, idx + 0.2, idx + 0.3], dtype=np.float64)
        next_state = state + 1.0
        buffer.push(state, action=idx % 2, reward=1.0, next_state=next_state, done=(idx == 5))

    batch = buffer.sample(batch_size=4)
    assert isinstance(batch, TransitionBatch)

    assert isinstance(batch.states, torch.Tensor)
    assert isinstance(batch.actions, torch.Tensor)
    assert isinstance(batch.rewards, torch.Tensor)
    assert isinstance(batch.next_states, torch.Tensor)
    assert isinstance(batch.dones, torch.Tensor)

    assert batch.states.shape == (4, 4)
    assert batch.actions.shape == (4,)
    assert batch.rewards.shape == (4,)
    assert batch.next_states.shape == (4, 4)
    assert batch.dones.shape == (4,)

    assert batch.states.dtype == torch.float32
    assert batch.actions.dtype == torch.int64
    assert batch.rewards.dtype == torch.float32
    assert batch.next_states.dtype == torch.float32
    assert batch.dones.dtype == torch.float32


def test_sample_without_replacement() -> None:
    """Verifica que no se repitan transiciones dentro de un mismo mini-lote."""
    buffer = ReplayBuffer(capacity=20, seed=123)
    for idx in range(15):
        state = np.array([float(idx), 0.0], dtype=np.float32)
        buffer.push(state, action=0, reward=float(idx), next_state=state + 1.0, done=False)

    batch = buffer.sample(batch_size=15)
    values = batch.states[:, 0].tolist()
    assert len(set(values)) == 15


def test_sample_invalid_batch_size_raises() -> None:
    """Verifica validaciones de batch_size inválido o mayor a la ocupación actual."""
    buffer = ReplayBuffer(capacity=5, seed=0)
    state = np.zeros(4, dtype=np.float32)
    buffer.push(state, 0, 1.0, state, False)

    with pytest.raises(ValueError):
        buffer.sample(0)
    with pytest.raises(ValueError):
        buffer.sample(-1)
    with pytest.raises(ValueError):
        buffer.sample(2)


def test_sample_reproducibility_with_seed() -> None:
    """Verifica que dos buffers idénticos con la misma semilla sampleen igual."""
    buffer_a = ReplayBuffer(capacity=20, seed=99)
    buffer_b = ReplayBuffer(capacity=20, seed=99)

    for idx in range(12):
        state = np.array([float(idx), float(idx * 2)], dtype=np.float32)
        buffer_a.push(state, idx % 2, float(idx), state + 0.5, idx == 11)
        buffer_b.push(state, idx % 2, float(idx), state + 0.5, idx == 11)

    batch_a = buffer_a.sample(batch_size=6)
    batch_b = buffer_b.sample(batch_size=6)

    assert torch.equal(batch_a.states, batch_b.states)
    assert torch.equal(batch_a.actions, batch_b.actions)
    assert torch.equal(batch_a.rewards, batch_b.rewards)
    assert torch.equal(batch_a.next_states, batch_b.next_states)
    assert torch.equal(batch_a.dones, batch_b.dones)


def test_clear_resets_buffer() -> None:
    """Verifica que clear vacíe el buffer por completo."""
    buffer = ReplayBuffer(capacity=5, seed=3)
    state = np.zeros(4, dtype=np.float32)
    buffer.push(state, 0, 1.0, state, False)
    assert len(buffer) == 1

    buffer.clear()
    assert len(buffer) == 0
    assert not buffer.is_ready(1)
