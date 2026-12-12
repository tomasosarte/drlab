from __future__ import annotations
import numpy as np
import torch as th
from typing import Tuple

from drlab.replay.transition_batch import TransitionBatch

class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...] = (1,),
        continuous_actions: bool = False,
        device: th.device | str = "cpu",
    ):
        self.capacity = int(capacity)
        self.device = th.device(device)
        self.obs_shape = obs_shape
        self.action_shape = action_shape
        self.continuous_actions = continuous_actions

        self.states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.float32)

        action_dtype = np.float32 if continuous_actions else np.int64
        self.actions = np.zeros((capacity, *action_shape), dtype=action_dtype)

        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.terminated = np.zeros((capacity, 1), dtype=np.bool_)
        self.truncated = np.zeros((capacity, 1), dtype=np.bool_)
        self.returns = np.zeros((capacity, 1), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def reset(self) -> None:
        """Remove all transitions from the buffer."""
        self.ptr = 0
        self.size = 0

    def add(
        self,
        states: np.ndarray,       # [B, *obs_shape]
        actions: np.ndarray,      # [B] or [B,1]
        rewards: np.ndarray,      # [B] or [B,1]
        terminated: np.ndarray,   # [B] or [B,1] (bool)
        truncated: np.ndarray,    # [B] or [B,1] (bool)
        next_states: np.ndarray,  # [B, *obs_shape]
        returns: np.ndarray       # [B, 1]

    ) -> None:
        B = states.shape[0]
        assert states.shape[1:] == self.obs_shape
        assert next_states.shape[1:] == self.obs_shape
        assert B <= self.capacity, f"Batch size B={B} must be <= capacity={self.capacity}"

        if self.continuous_actions:
            actions = np.asarray(actions, dtype=np.float32).reshape(B, *self.action_shape)
        else:
            actions = np.asarray(actions, dtype=np.int64).reshape(B, 1)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(B, 1)
        terminated = np.asarray(terminated, dtype=np.bool_).reshape(B, 1)
        truncated = np.asarray(truncated, dtype=np.bool_).reshape(B, 1)
        returns = np.asarray(returns, dtype=np.float32).reshape(B, 1)

        idx = (self.ptr + np.arange(B)) % self.capacity

        self.states[idx] = states
        self.next_states[idx] = next_states
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.terminated[idx] = terminated
        self.truncated[idx] = truncated
        self.returns[idx] = returns

        self.ptr = (self.ptr + B) % self.capacity
        self.size = min(self.size + B, self.capacity)

    def get_all(self) -> TransitionBatch:
        return TransitionBatch(
            states=self.states[:self.size],
            actions=self.actions[:self.size],
            rewards=self.rewards[:self.size],
            terminated=self.terminated[:self.size],
            truncated=self.truncated[:self.size],
            next_states=self.next_states[:self.size],
            returns=self.returns[:self.size],
        ).to(self.device)

    def sample(self, batch_size: int, repeats: int | None = None) -> TransitionBatch:
        """Sample with replacement, adding a leading minibatch axis when requested."""
        if self.size == 0:
            raise ValueError("Cannot sample from an empty buffer.")
        if repeats is not None and repeats < 1:
            raise ValueError("repeats must be at least 1.")

        size = min(int(batch_size), self.size)
        shape = size if repeats is None else (repeats, size)
        idx = np.random.randint(0, self.size, size=shape)

        return TransitionBatch(
            states=self.states[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            terminated=self.terminated[idx],
            truncated=self.truncated[idx],
            next_states=self.next_states[idx],
            returns=self.returns[idx],
        ).to(self.device)
