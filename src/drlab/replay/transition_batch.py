from __future__ import annotations
import numpy as np
import torch as th
from dataclasses import dataclass

@dataclass
class TransitionBatch:
    """Aligned transition fields, optionally with a leading minibatch axis."""

    states: th.Tensor | np.ndarray       # [B, obs_dim]
    actions: th.Tensor | np.ndarray      # [B, 1] (int64/float32)
    rewards: th.Tensor | np.ndarray      # [B, 1] (float)
    terminated: th.Tensor | np.ndarray   # [B, 1] (bool), disables bootstrapping
    truncated: th.Tensor | np.ndarray    # [B, 1] (bool), ends an episode only
    next_states: th.Tensor | np.ndarray  # [B, obs_dim]
    returns: th.Tensor | np.ndarray      # [B, 1] (float)

    def __getitem__(self, index: int | slice) -> TransitionBatch:
        """Index the first axis of every field."""
        return TransitionBatch(
            states=self.states[index],
            actions=self.actions[index],
            rewards=self.rewards[index],
            terminated=self.terminated[index],
            truncated=self.truncated[index],
            next_states=self.next_states[index],
            returns=self.returns[index],
        )

    def to(self, device: th.device | str) -> TransitionBatch:
        return TransitionBatch(
            states=th.as_tensor(self.states, device=device),
            actions=th.as_tensor(self.actions, device=device),
            rewards=th.as_tensor(self.rewards, device=device),
            terminated=th.as_tensor(self.terminated, device=device),
            truncated=th.as_tensor(self.truncated, device=device),
            next_states=th.as_tensor(self.next_states, device=device),
            returns=th.as_tensor(self.returns, device=device),
        )

    def cat(self, other: TransitionBatch) -> TransitionBatch:
        return TransitionBatch(
            states=th.cat([self.states, other.states], dim=0),
            actions=th.cat([self.actions, other.actions], dim=0),
            rewards=th.cat([self.rewards, other.rewards], dim=0),
            terminated=th.cat([self.terminated, other.terminated], dim=0),
            truncated=th.cat([self.truncated, other.truncated], dim=0),
            next_states=th.cat([self.next_states, other.next_states], dim=0),
            returns=th.cat([self.returns, other.returns], dim=0),
        )
