import math
from collections.abc import Callable

import torch as th
import torch.nn.functional as F

from ._cuda_graph import TensorBatch, _GraphedUpdate
from .base import OffPolicyLearner
from .configs import SACConfig


ActorGradResult = tuple[th.Tensor, th.Tensor, th.Tensor]


class SACLearner(OffPolicyLearner):
    config: SACConfig

    def __init__(
        self,
        actor: th.nn.Module,
        critic1: th.nn.Module,
        critic2: th.nn.Module,
        actor_optimizer: th.optim.Optimizer,
        critic_optimizer: th.optim.Optimizer,
        config: SACConfig,
    ):
        super().__init__(config)

        if (config.cuda_graph_critics or config.cuda_graph_actor) and self.device.type != "cuda":
            raise ValueError("cuda_graph_critics and cuda_graph_actor require a CUDA device.")

        if not self.use_target_model:
            raise ValueError("SAC requires target critics, so use_target_model=True.")

        self.actor = actor.to(self.device)
        self.critic1 = critic1.to(self.device)
        self.critic2 = critic2.to(self.device)

        self.critic1_target = self.make_target_model(self.critic1)
        self.critic2_target = self.make_target_model(self.critic2)

        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer

        self._validate_optimizer_parameters(
            self.actor_optimizer,
            self.actor.parameters(),
            "actor_optimizer",
        )
        self._validate_optimizer_parameters(
            self.critic_optimizer,
            [
                *self.critic1.parameters(),
                *self.critic2.parameters(),
            ],
            "critic_optimizer",
        )

        self.criterion = config.criterion

        # Entropy tuning parameters
        self.target_entropy = config.target_entropy
        if self.target_entropy is None:
            self.target_entropy = -float(config.action_dim)

        self.log_alpha = th.nn.Parameter(
            th.tensor(math.log(config.initial_alpha), device=self.device)
        )

        self.alpha_optimizer = th.optim.Adam(
            [self.log_alpha],
            lr=config.alpha_lr,
        )

        self._run_critics: Callable[[TensorBatch], th.Tensor] = self._critic_grads
        self._run_actor: Callable[[TensorBatch], ActorGradResult] = self._actor_grads
        if config.cuda_graph_critics:
            self._run_critics = _GraphedUpdate(self._critic_grads, lambda: self.critic_optimizer)
        if config.cuda_graph_actor:
            self._run_actor = _GraphedUpdate(self._actor_grads, lambda: self.actor_optimizer)

    def invalidate_update_graphs(self) -> None:
        """Recapture after changing parameters or Python settings used by the updates."""
        for update in (self._run_critics, self._run_actor):
            if isinstance(update, _GraphedUpdate):
                update.reset()

    def reset_optimizers(self) -> None:
        """Clear the state of every optimizer owned by the learner."""
        for optimizer in (
            self.actor_optimizer,
            self.critic_optimizer,
            self.alpha_optimizer,
        ):
            optimizer.state.clear()
        self.invalidate_update_graphs()

    def reset_log_alpha(self, initial_alpha: float | None = None) -> None:
        """Reset the entropy temperature to an initial value."""
        value = self.config.initial_alpha if initial_alpha is None else initial_alpha
        if value <= 0.0:
            raise ValueError("initial_alpha must be > 0.")

        with th.no_grad():
            self.log_alpha.fill_(math.log(value))

    @property
    def alpha(self) -> th.Tensor:
        return self.log_alpha.exp()

    def _get_policy_params(self, states: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        output = self.actor(states)
        mean = output[:, : self.config.action_dim]
        log_std = output[:, self.config.action_dim :]
        log_std = th.clamp(log_std, self.config.min_log_std, self.config.max_log_std)
        return mean, log_std

    def get_policy_dist(self, states: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        mean, log_std = self._get_policy_params(states)
        std = th.exp(log_std)
        return mean, std

    def sample_action_and_log_prob(
        self,
        obs: th.Tensor,
        deterministic: bool = False,
    ) -> tuple[th.Tensor, th.Tensor]:
        mean, log_std = self._get_policy_params(obs)

        if deterministic:
            u = mean
            return th.tanh(u), th.zeros(obs.shape[0], 1, device=obs.device)

        # Specialized reparameterized Gaussian sampling avoids the generic
        # distribution object's redundant scale and normalized-noise work.
        eps = th.randn_like(mean)
        u = mean + th.exp(log_std) * eps
        action = th.tanh(u)

        log_prob = -0.5 * (
            eps.square() + 2.0 * log_std + math.log(2.0 * math.pi)
        )
        # Numerically stable tanh correction (SAC paper, Appendix C):
        # avoids log(1 - tanh(u)^2), which loses precision as |u| grows.
        log_prob -= 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = log_prob.sum(dim=-1, keepdim=True)  # Sum over action dimensions

        return action, log_prob

    def _critic_loss(
        self,
        rewards: th.Tensor,      # float32, [B,1]
        terminated: th.Tensor,   # bool or float(0/1), [B,1]
        states: th.Tensor,       # float32, [B, obs_dim] or [B,C,H,W]
        actions: th.Tensor,      # float32, [B, action_dim]
        next_states: th.Tensor,  # float32, same as states
    ) -> th.Tensor:
        with th.no_grad():
            next_actions, next_log_probs = self.sample_action_and_log_prob(next_states)

            next_action_states = th.cat([next_states, next_actions], dim=-1)
            target_q1 = self.critic1_target(next_action_states)
            target_q2 = self.critic2_target(next_action_states)
            target_q = th.min(target_q1, target_q2)

            not_terminated = 1.0 - terminated.float()
            targets = rewards + self.config.gamma * (
                not_terminated * (target_q - self.alpha.detach() * next_log_probs)
            )

        action_states = th.cat([states, actions], dim=-1)
        current_q1 = self.critic1(action_states)
        current_q2 = self.critic2(action_states)

        critic1_loss = self.criterion(current_q1, targets)
        critic2_loss = self.criterion(current_q2, targets)
        return critic1_loss + critic2_loss

    def _policy_loss(
        self,
        states: th.Tensor,  # float32, [B, obs_dim] or [B,C,H,W]
    ) -> tuple[th.Tensor, th.Tensor]:
        new_actions, log_probs = self.sample_action_and_log_prob(states)
        new_action_states = th.cat([states, new_actions], dim=-1)
        new_q1 = self.critic1(new_action_states)
        new_q2 = self.critic2(new_action_states)
        new_q = th.min(new_q1, new_q2)

        policy_loss = (self.alpha.detach() * log_probs - new_q).mean()
        return policy_loss, log_probs

    def _alpha_loss(self, log_probs: th.Tensor) -> th.Tensor:
        return -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()

    def _critic_grads(self, batch: TensorBatch) -> th.Tensor:
        critic_loss = self._critic_loss(*batch)
        self._backward(
            critic_loss,
            optimizer=self.critic_optimizer,
            parameters=[
                self.critic1.parameters(),
                self.critic2.parameters(),
            ],
            clipnorm=self.clipnorm,
        )
        return critic_loss.detach()

    def _actor_grads(self, batch: TensorBatch) -> ActorGradResult:
        rewards, terminated, states, actions, next_states = batch
        policy_loss, log_probs = self._policy_loss(states)
        reg_loss = self.regularization_loss(
            self.actor,
            rewards=rewards,
            terminated=terminated,
            states=states,
            actions=actions,
            next_states=next_states,
        )
        self._backward(
            policy_loss + reg_loss,
            optimizer=self.actor_optimizer,
            parameters=[self.actor.parameters()],
            clipnorm=self.clipnorm,
        )
        return policy_loss.detach(), reg_loss.detach(), log_probs.detach()

    def train(
        self,
        rewards: th.Tensor,      # float32, [B,1]
        terminated: th.Tensor,   # bool or float(0/1), [B,1]
        states: th.Tensor,       # float32, [B, obs_dim] or [B,C,H,W]
        actions: th.Tensor,      # float32, [B, action_dim]
        next_states: th.Tensor,  # float32, same as states
    ) -> float:
        self.actor.train(True)
        self.critic1.train(True)
        self.critic2.train(True)

        batch = (rewards, terminated, states, actions, next_states)

        # 1. Update critics
        critic_loss = self._run_critics(batch)
        self.critic_optimizer.step()

        # 2. Update actor with the updated critics
        policy_loss, reg_loss, log_probs = self._run_actor(batch)
        self.actor_optimizer.step()

        # 3. Update alpha
        alpha_loss = self._alpha_loss(log_probs)
        self.optimize(
            alpha_loss,
            optimizer=self.alpha_optimizer,
            parameters=[[self.log_alpha]],
            clipnorm=self.clipnorm,
        )

        # Update target networks
        self.update_targets([
            (self.critic1_target, self.critic1),
            (self.critic2_target, self.critic2),
        ])

        # A single batched host transfer avoids five separate device
        # synchronizations (one per .item() call) on every training step.
        with th.no_grad():
            loss = (policy_loss + reg_loss) + critic_loss + alpha_loss
            losses = th.stack(
                [policy_loss, critic_loss, alpha_loss, reg_loss, loss]
            ).tolist()
        names = ("actor", "critic", "alpha", "regularization", "total")
        self.last_losses = dict(zip(names, losses, strict=True))
        return self.last_losses["total"]
