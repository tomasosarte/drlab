import unittest
from itertools import product
from unittest.mock import patch

import torch as th

from drlab.learners import (
    ActorCriticConfig,
    ActorCriticLearner,
    DQNConfig,
    DQNLearner,
    OffPolicyLearner,
    PPOConfig,
    PPOLearner,
    ReinforceConfig,
    ReinforceLearner,
    SACConfig,
    SACLearner,
)
from drlab.learners.off_policy._cuda_graph import _GraphedUpdate


def parameters_changed(model, before):
    return any(
        not th.allclose(param.detach(), old)
        for param, old in zip(model.parameters(), before)
    )


def populate_optimizer_state(optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss = sum(
        parameter.square().sum()
        for group in optimizer.param_groups
        for parameter in group["params"]
    )
    loss.backward()
    optimizer.step()


def assert_optimizer_state_reset(test_case, optimizer):
    test_case.assertEqual(len(optimizer.state), 0)
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            test_case.assertIsNotNone(parameter.grad)


def make_graph_test_sac(device, optimizer_type, **config_options):
    actor = th.nn.Linear(4, 4, device=device)
    critic1 = th.nn.Linear(6, 1, device=device)
    critic2 = th.nn.Linear(6, 1, device=device)
    return SACLearner(
        actor=actor,
        critic1=critic1,
        critic2=critic2,
        actor_optimizer=optimizer_type(actor.parameters(), lr=3e-4),
        critic_optimizer=optimizer_type([*critic1.parameters(), *critic2.parameters()], lr=3e-4),
        config=SACConfig(
            device=device,
            action_shape=(2,),
            **config_options,
        ),
    )


class LearnerSmokeTest(unittest.TestCase):
    def test_sac_cuda_graph_flags_require_cuda_device(self):
        for flag in ("cuda_graph_critics", "cuda_graph_actor"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "require a CUDA device"):
                make_graph_test_sac("cpu", th.optim.Adam, **{flag: True})

    @unittest.skipUnless(th.cuda.is_available(), "CUDA is required for graph replay")
    def test_sac_cuda_graphs_match_eager_across_recaptures(self):
        graph_modes = ((True, False), (False, True), (True, True))
        for optimizer_type, (capture_critics, capture_actor) in product(
            (th.optim.Adam, th.optim.SGD), graph_modes,
        ):
            with self.subTest(
                optimizer=optimizer_type.__name__, critics=capture_critics, actor=capture_actor,
            ), th.random.fork_rng(devices=[0]):
                th.manual_seed(19)
                eager = make_graph_test_sac("cuda:0", optimizer_type)
                th.manual_seed(19)
                graphed = make_graph_test_sac(
                    "cuda:0", optimizer_type,
                    cuda_graph_critics=capture_critics, cuda_graph_actor=capture_actor,
                )
                self.assertEqual(isinstance(graphed._run_critics, _GraphedUpdate), capture_critics)
                self.assertEqual(isinstance(graphed._run_actor, _GraphedUpdate), capture_actor)
                updates = tuple(
                    update for update in (graphed._run_critics, graphed._run_actor)
                    if isinstance(update, _GraphedUpdate)
                )

                if optimizer_type is th.optim.SGD:
                    # Check that replay reattaches gradients if step() clears them.
                    def clear_grads(optimizer, args, kwargs):
                        optimizer.zero_grad(set_to_none=True)

                    for learner in (eager, graphed):
                        learner.actor_optimizer.register_step_post_hook(clear_grads)
                        learner.critic_optimizer.register_step_post_hook(clear_grads)

                data_rng = th.Generator().manual_seed(7)
                for step, size in enumerate([4] * 5 + [6] * 10):
                    if step == 10:
                        eager.reset_optimizers()
                        graphed.reset_optimizers()
                        self.assertTrue(all(update._capture is None for update in updates))

                    batch = (
                        th.randn(size, 1, generator=data_rng).to("cuda:0"),
                        th.zeros(size, 1, dtype=th.bool, device="cuda:0"),
                        th.randn(size, 4, generator=data_rng).to("cuda:0"),
                        th.randn(size, 2, generator=data_rng).to("cuda:0"),
                        th.randn(size, 4, generator=data_rng).to("cuda:0"),
                    )
                    rng = th.cuda.get_rng_state("cuda:0")
                    eager.train(*batch)
                    expected_rng = th.cuda.get_rng_state("cuda:0")
                    th.cuda.set_rng_state(rng, "cuda:0")
                    graphed.train(*batch)

                    self.assertTrue(th.equal(th.cuda.get_rng_state("cuda:0"), expected_rng))
                    self.assertTrue(all(
                        (update._capture is not None) == (step % 5 >= 3)
                        for update in updates
                    ))
                    th.testing.assert_close(graphed.last_losses, eager.last_losses, rtol=1e-5, atol=1e-6)
                    for name in ("actor", "critic1", "critic2", "critic1_target", "critic2_target",
                                 "actor_optimizer", "critic_optimizer", "alpha_optimizer"):
                        th.testing.assert_close(
                            getattr(graphed, name).state_dict(), getattr(eager, name).state_dict(),
                        )
                    for name in ("actor", "critic1", "critic2"):
                        for actual, expected in zip(
                            getattr(graphed, name).parameters(),
                            getattr(eager, name).parameters(),
                            strict=True,
                        ):
                            th.testing.assert_close(actual.grad, expected.grad)
                    th.testing.assert_close(graphed.log_alpha, eager.log_alpha)

    def test_all_on_policy_learners_reset_their_optimizer(self):
        cases = (
            (ReinforceLearner, ReinforceConfig(num_actions=2), 2),
            (ActorCriticLearner, ActorCriticConfig(num_actions=2), 3),
            (PPOLearner, PPOConfig(num_actions=2), 3),
        )

        for learner_type, config, output_size in cases:
            with self.subTest(learner=learner_type.__name__):
                actor = th.nn.Linear(4, output_size)
                optimizer = th.optim.Adam(actor.parameters())
                learner = learner_type(actor, optimizer, config)
                populate_optimizer_state(optimizer)

                learner.reset_optimizers()

                assert_optimizer_state_reset(self, optimizer)

    def test_dqn_resets_its_optimizer(self):
        model = th.nn.Linear(4, 2)
        optimizer = th.optim.Adam(model.parameters())
        learner = DQNLearner(
            model,
            optimizer,
            DQNConfig(num_actions=2),
        )
        populate_optimizer_state(optimizer)

        learner.reset_optimizers()

        assert_optimizer_state_reset(self, optimizer)

    def test_sac_resets_all_three_optimizers(self):
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Linear(obs_dim, 2 * action_dim)
        critic1 = th.nn.Linear(obs_dim + action_dim, 1)
        critic2 = th.nn.Linear(obs_dim + action_dim, 1)
        actor_optimizer = th.optim.Adam(actor.parameters())
        critic_optimizer = th.optim.Adam(
            [*critic1.parameters(), *critic2.parameters()]
        )
        learner = SACLearner(
            actor=actor,
            critic1=critic1,
            critic2=critic2,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            config=SACConfig(action_shape=(action_dim,)),
        )
        optimizers = (
            actor_optimizer,
            critic_optimizer,
            learner.alpha_optimizer,
        )
        for optimizer in optimizers:
            populate_optimizer_state(optimizer)

        learner.reset_optimizers()

        for optimizer in optimizers:
            assert_optimizer_state_reset(self, optimizer)

    def test_sac_reset_log_alpha_defaults_to_configured_initial_alpha(self):
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Linear(obs_dim, 2 * action_dim)
        critic1 = th.nn.Linear(obs_dim + action_dim, 1)
        critic2 = th.nn.Linear(obs_dim + action_dim, 1)
        learner = SACLearner(
            actor=actor,
            critic1=critic1,
            critic2=critic2,
            actor_optimizer=th.optim.Adam(actor.parameters()),
            critic_optimizer=th.optim.Adam(
                [*critic1.parameters(), *critic2.parameters()]
            ),
            config=SACConfig(action_shape=(action_dim,), initial_alpha=0.2),
        )

        with th.no_grad():
            learner.log_alpha.fill_(5.0)
        self.assertNotAlmostEqual(learner.alpha.item(), 0.2)

        learner.reset_log_alpha()

        self.assertAlmostEqual(learner.alpha.item(), 0.2)

    def test_sac_reset_log_alpha_accepts_explicit_value(self):
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Linear(obs_dim, 2 * action_dim)
        critic1 = th.nn.Linear(obs_dim + action_dim, 1)
        critic2 = th.nn.Linear(obs_dim + action_dim, 1)
        learner = SACLearner(
            actor=actor,
            critic1=critic1,
            critic2=critic2,
            actor_optimizer=th.optim.Adam(actor.parameters()),
            critic_optimizer=th.optim.Adam(
                [*critic1.parameters(), *critic2.parameters()]
            ),
            config=SACConfig(action_shape=(action_dim,), initial_alpha=0.2),
        )

        learner.reset_log_alpha(initial_alpha=1.5)

        self.assertAlmostEqual(learner.alpha.item(), 1.5)

        with self.assertRaisesRegex(ValueError, "initial_alpha must be > 0"):
            learner.reset_log_alpha(initial_alpha=0.0)

    def test_soft_target_update_matches_original_arithmetic_exactly(self):
        source1 = th.nn.Linear(4, 3)
        source2 = th.nn.Linear(3, 2)
        target1 = th.nn.Linear(4, 3)
        target2 = th.nn.Linear(3, 2)
        expected1 = th.nn.Linear(4, 3)
        expected2 = th.nn.Linear(3, 2)
        expected1.load_state_dict(target1.state_dict())
        expected2.load_state_dict(target2.state_dict())

        model = th.nn.Linear(1, 2)
        learner = DQNLearner(
            model,
            th.optim.SGD(model.parameters(), lr=0.1),
            DQNConfig(num_actions=2, soft_target_update_param=0.005),
        )

        with th.no_grad():
            for target, source in ((expected1, source1), (expected2, source2)):
                for target_param, source_param in zip(
                    target.parameters(), source.parameters()
                ):
                    target_param.data.mul_(0.995)
                    target_param.data.add_(0.005 * source_param.data)

        learner.update_targets([(target1, source1), (target2, source2)])

        for actual, expected in zip(
            [*target1.parameters(), *target2.parameters()],
            [*expected1.parameters(), *expected2.parameters()],
        ):
            self.assertTrue(th.equal(actual, expected))

    def test_dqn_train_step_returns_float_and_updates_parameters(self):
        th.manual_seed(0)
        model = th.nn.Sequential(
            th.nn.Linear(4, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 2),
        )
        optimizer = th.optim.SGD(model.parameters(), lr=0.05)
        learner = DQNLearner(
            model,
            optimizer,
            DQNConfig(
                num_actions=2,
                double_q=True,
                use_target_model=True,
                soft_target_update_param=0.5,
            ),
        )
        before = [param.detach().clone() for param in model.parameters()]

        with patch(
            "torch.nn.utils.clip_grad_norm_",
            wraps=th.nn.utils.clip_grad_norm_,
        ) as clip_grad_norm:
            loss = learner.train(
                rewards=th.tensor([[1.0], [0.0], [1.0]]),
                terminated=th.tensor([[False], [True], [False]]),
                states=th.randn(3, 4),
                actions=th.tensor([[0], [1], [0]], dtype=th.long),
                next_states=th.randn(3, 4),
            )

        self.assertIsInstance(loss, float)
        self.assertIsInstance(learner, OffPolicyLearner)
        self.assertTrue(th.isfinite(th.tensor(loss)))
        self.assertTrue(parameters_changed(model, before))
        self.assertEqual(clip_grad_norm.call_count, 1)

    def test_dqn_gradient_clipping_can_be_disabled(self):
        model = th.nn.Linear(4, 2)
        learner = DQNLearner(
            model,
            th.optim.SGD(model.parameters(), lr=0.05),
            DQNConfig(
                num_actions=2,
                clipnorm=None,
            ),
        )

        with patch("torch.nn.utils.clip_grad_norm_") as clip_grad_norm:
            learner.train(
                rewards=th.tensor([[1.0], [0.0]]),
                terminated=th.tensor([[False], [True]]),
                states=th.randn(2, 4),
                actions=th.tensor([[0], [1]], dtype=th.long),
                next_states=th.randn(2, 4),
            )

        clip_grad_norm.assert_not_called()

    def test_sac_train_step_returns_float_and_updates_parameters(self):
        th.manual_seed(0)
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Sequential(
            th.nn.Linear(obs_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 2 * action_dim),
        )
        critic1 = th.nn.Sequential(
            th.nn.Linear(obs_dim + action_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 1),
        )
        critic2 = th.nn.Sequential(
            th.nn.Linear(obs_dim + action_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 1),
        )
        learner = SACLearner(
            actor=actor,
            critic1=critic1,
            critic2=critic2,
            actor_optimizer=th.optim.SGD(actor.parameters(), lr=0.05),
            critic_optimizer=th.optim.SGD(
                [*critic1.parameters(), *critic2.parameters()],
                lr=0.05,
            ),
            config=SACConfig(action_shape=(action_dim,), initial_alpha=0.2),
        )
        actor_before = [param.detach().clone() for param in actor.parameters()]
        critic1_before = [param.detach().clone() for param in critic1.parameters()]
        critic2_before = [param.detach().clone() for param in critic2.parameters()]
        critic_grad_calls = {
            id(parameter): 0
            for parameter in (*critic1.parameters(), *critic2.parameters())
        }
        hooks = []
        for parameter in (*critic1.parameters(), *critic2.parameters()):
            parameter_id = id(parameter)
            hooks.append(
                parameter.register_hook(
                    lambda gradient, parameter_id=parameter_id: critic_grad_calls.__setitem__(
                        parameter_id,
                        critic_grad_calls[parameter_id] + 1,
                    )
                )
            )

        self.assertAlmostEqual(learner.alpha.item(), 0.2)

        probe_states = th.randn(3, obs_dim)
        th.manual_seed(123)
        sampled_actions, sampled_log_probs = learner.sample_action_and_log_prob(
            probe_states
        )
        th.manual_seed(123)
        mean, std = learner.get_policy_dist(probe_states)
        dist = th.distributions.Normal(mean, std, validate_args=False)
        unsquashed_actions = dist.rsample()
        expected_actions = th.tanh(unsquashed_actions)
        expected_log_probs = dist.log_prob(unsquashed_actions)
        expected_log_probs -= th.log(1.0 - expected_actions.pow(2) + 1e-6)
        expected_log_probs = expected_log_probs.sum(dim=-1, keepdim=True)

        self.assertTrue(th.equal(sampled_actions, expected_actions))
        self.assertTrue(
            th.allclose(sampled_log_probs, expected_log_probs, atol=1e-6, rtol=1e-5)
        )

        with patch(
            "torch.nn.utils.clip_grad_norm_",
            wraps=th.nn.utils.clip_grad_norm_,
        ) as clip_grad_norm:
            loss = learner.train(
                rewards=th.tensor([[1.0], [0.0], [1.0]]),
                terminated=th.tensor([[False], [True], [False]]),
                states=th.randn(3, obs_dim),
                actions=th.randn(3, action_dim).tanh(),
                next_states=th.randn(3, obs_dim),
            )

        self.assertIsInstance(loss, float)
        self.assertTrue(th.isfinite(th.tensor(loss)))
        self.assertTrue(parameters_changed(actor, actor_before))
        self.assertTrue(parameters_changed(critic1, critic1_before))
        self.assertTrue(parameters_changed(critic2, critic2_before))
        self.assertTrue(all(call_count == 1 for call_count in critic_grad_calls.values()))
        self.assertEqual(clip_grad_norm.call_count, 4)
        self.assertEqual(
            set(learner.last_losses),
            {"actor", "critic", "alpha", "regularization", "total"},
        )
        for hook in hooks:
            hook.remove()

    def test_sac_initial_alpha_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "initial_alpha must be > 0"):
            SACConfig(initial_alpha=0.0)

    def test_sac_validates_actor_and_critic_optimizer_parameters(self):
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Linear(obs_dim, 2 * action_dim)
        critic1 = th.nn.Linear(obs_dim + action_dim, 1)
        critic2 = th.nn.Linear(obs_dim + action_dim, 1)
        critic_parameters = [*critic1.parameters(), *critic2.parameters()]

        with self.assertRaisesRegex(
            ValueError,
            "actor_optimizer must contain exactly its model parameters",
        ):
            SACLearner(
                actor=actor,
                critic1=critic1,
                critic2=critic2,
                actor_optimizer=th.optim.SGD(critic1.parameters(), lr=0.05),
                critic_optimizer=th.optim.SGD(critic_parameters, lr=0.05),
                config=SACConfig(action_shape=(action_dim,)),
            )

        with self.assertRaisesRegex(
            ValueError,
            "critic_optimizer must contain exactly its model parameters",
        ):
            SACLearner(
                actor=actor,
                critic1=critic1,
                critic2=critic2,
                actor_optimizer=th.optim.SGD(actor.parameters(), lr=0.05),
                critic_optimizer=th.optim.SGD(critic1.parameters(), lr=0.05),
                config=SACConfig(action_shape=(action_dim,)),
            )

    def test_sac_actor_regularizer_contributes_to_loss(self):
        th.manual_seed(0)
        obs_dim = 4
        action_dim = 2
        actor = th.nn.Sequential(
            th.nn.Linear(obs_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 2 * action_dim),
        )
        critic1 = th.nn.Sequential(
            th.nn.Linear(obs_dim + action_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 1),
        )
        critic2 = th.nn.Sequential(
            th.nn.Linear(obs_dim + action_dim, 8),
            th.nn.ReLU(),
            th.nn.Linear(8, 1),
        )
        calls = []

        def actor_l2(model, rewards, terminated, states, actions, next_states):
            calls.append(model)
            return sum(param.square().sum() for param in model.parameters())

        learner = SACLearner(
            actor=actor,
            critic1=critic1,
            critic2=critic2,
            actor_optimizer=th.optim.SGD(actor.parameters(), lr=0.05),
            critic_optimizer=th.optim.SGD(
                [*critic1.parameters(), *critic2.parameters()],
                lr=0.05,
            ),
            config=SACConfig(
                action_shape=(action_dim,),
                regularizers=[actor_l2],
                reg_lams=[0.01],
            ),
        )

        learner.train(
            rewards=th.tensor([[1.0], [0.0], [1.0]]),
            terminated=th.tensor([[False], [True], [False]]),
            states=th.randn(3, obs_dim),
            actions=th.randn(3, action_dim).tanh(),
            next_states=th.randn(3, obs_dim),
        )

        self.assertEqual(calls, [actor])
        self.assertGreater(learner.last_losses["regularization"], 0.0)

    def test_reinforce_train_step_returns_float_and_updates_parameters(self):
        th.manual_seed(0)
        actor = th.nn.Sequential(
            th.nn.Linear(4, 8),
            th.nn.Tanh(),
            th.nn.Linear(8, 2),
        )
        optimizer = th.optim.SGD(actor.parameters(), lr=0.05)
        learner = ReinforceLearner(
            actor,
            optimizer,
            ReinforceConfig(num_actions=2, normalize_returns=True),
        )
        before = [param.detach().clone() for param in actor.parameters()]

        loss = learner.train(
            rewards=th.tensor([[1.0], [0.5], [0.0]]),
            terminated=th.tensor([[False], [False], [True]]),
            states=th.randn(3, 4),
            actions=th.tensor([[0], [1], [0]], dtype=th.long),
            next_states=th.randn(3, 4),
            returns=th.tensor([[1.4], [0.5], [0.0]]),
        )

        self.assertIsInstance(loss, float)
        self.assertTrue(th.isfinite(th.tensor(loss)))
        self.assertTrue(parameters_changed(actor, before))

    def test_actor_critic_train_step_returns_float_and_updates_parameters(self):
        th.manual_seed(0)
        actor = th.nn.Sequential(
            th.nn.Linear(4, 8),
            th.nn.Tanh(),
            th.nn.Linear(8, 3),
        )
        optimizer = th.optim.SGD(actor.parameters(), lr=0.05)
        learner = ActorCriticLearner(
            actor,
            optimizer,
            ActorCriticConfig(num_actions=2, value_lambda=0.2),
        )
        before = [param.detach().clone() for param in actor.parameters()]

        loss = learner.train(
            rewards=th.tensor([[1.0], [0.5], [0.0]]),
            terminated=th.tensor([[False], [False], [True]]),
            states=th.randn(3, 4),
            actions=th.tensor([[0], [1], [0]], dtype=th.long),
            next_states=th.randn(3, 4),
            returns=th.tensor([[1.4], [0.5], [0.0]]),
        )

        self.assertIsInstance(loss, float)
        self.assertTrue(th.isfinite(th.tensor(loss)))
        self.assertTrue(parameters_changed(actor, before))

    def test_ppo_train_step_returns_float_and_updates_parameters(self):
        th.manual_seed(0)
        actor = th.nn.Sequential(
            th.nn.Linear(4, 8),
            th.nn.Tanh(),
            th.nn.Linear(8, 3),
        )
        optimizer = th.optim.SGD(actor.parameters(), lr=0.05)
        learner = PPOLearner(
            actor,
            optimizer,
            PPOConfig(num_actions=2, value_lambda=0.2, ppo_iterations=2),
        )
        before = [param.detach().clone() for param in actor.parameters()]

        loss = learner.train(
            rewards=th.tensor([[1.0], [0.5], [0.0]]),
            terminated=th.tensor([[False], [False], [True]]),
            states=th.randn(3, 4),
            actions=th.tensor([[0], [1], [0]], dtype=th.long),
            next_states=th.randn(3, 4),
            returns=th.tensor([[1.4], [0.5], [0.0]]),
        )

        self.assertIsInstance(loss, float)
        self.assertTrue(th.isfinite(th.tensor(loss)))
        self.assertTrue(parameters_changed(actor, before))
