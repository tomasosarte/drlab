# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.15] - 2026-12-12

### Added

- Added independent CUDA Graph options for SAC critic and actor gradients.
  Both are disabled by default and can be enabled in the MetaWorld example.

## [0.2.14] - 2026-12-12

### Added

- Added `batch_transfers` to group replay minibatch transfers for each update
  block when replay is enabled and `use_last_episode=False`.
- `ReplayBuffer.sample()` accepts `repeats` to sample a block, and
  `TransitionBatch` supports indexing the block one minibatch at a time.

## [0.2.13] - 2026-12-12

### Added

- Added optional CUDA Graph capture for action selection in `Runner` and
  `OffPolicyExperiment`, with `--cuda-graph-actions` in the SAC MetaWorld example.
  Random warmup and epsilon-greedy exploration run outside the graph. Capture
  preparation preserves the PyTorch RNG state.

### Fixed

- Off-policy regularization creates scalar tensors directly on the observation
  device, avoiding a host-to-device scalar transfer during CUDA capture.

## [0.2.12] - 2026-10-11

### Fixed

- `OffPolicyExperiment.run()` preserves restored step counts, schedules callbacks
  from that count, and initializes the progress bar accordingly.

## [0.2.11] - 2026-08-20

### Fixed

- `SACLearner.sample_action_and_log_prob()` now uses the SAC paper's
  (Appendix C) numerically stable tanh correction,
  `2*(log(2) - u - softplus(-2*u))`, computed directly from the
  pre-squash sample `u` instead of `log(1 - tanh(u)^2 + eps)`. The old
  form saturates once `tanh(u)` rounds to exactly +/-1 in float32
  (`|u| >~ 10`), after which the correction term - and its gradient -
  stops responding to further growth in `u`, silently losing the
  entropy term's corrective signal exactly when a policy is most
  overconfident.

## [0.2.10] - 2026-08-19

### Added

- Added `SACLearner.reset_log_alpha()` for resetting the entropy temperature
  to its initial value, useful at continual-learning task boundaries so each
  task tunes its own temperature independently.

## [0.2.9] - 2026-08-18

### Fixed

- Added the missing `reset_optimizers()` placeholder to `OffPolicyLearner`,
  keeping the base interface consistent with its concrete learners.

## [0.2.8] - 2026-08-18

### Added

- Added `ReplayBuffer.reset()` for removing all stored transitions and reusing
  the buffer.
- Added `reset_optimizers()` to all learners for clearing optimizer state.

## [0.2.7] - 2026-08-18

### Added

- Added a configurable single-task MetaWorld SAC example based on the
  Continual World setup, including reproducible seeding, task observations,
  episode-success reporting, and CPU/CUDA optimizer selection.

### Changed

- Expanded the examples documentation with MetaWorld setup and usage guidance.
- Batched SAC loss reporting into a single device-to-host transfer to reduce
  synchronization overhead during training.

## [0.2.6] - 2026-08-18

This version was published accidentally and contains no functional changes
from 0.2.5; it only updates the package version metadata.

## [0.2.5] - 2026-07-21

### Added

- Added validation that SAC actor and critic optimizers contain exactly the
  parameters of their corresponding models.

### Changed

- Replaced SAC's separate critic optimizers with one optimizer over both
  critics, while retaining independent gradient clipping for each critic.
- Updated the off-policy optimization helper to accept grouped parameter
  iterables and clip each group independently.

## [0.2.4] - 2026-07-21

### Added

- Added `SACConfig.initial_alpha` to configure SAC's entropy coefficient before
  automatic tuning, including validation that the value is positive.

### Changed

- Renamed the gradient-norm limit from `grad_norm_clip` to `clipnorm`. For
  off-policy learners, set `clipnorm=None` to disable clipping; the redundant
  `clip_grad` option has been removed.
- Refined the off-policy optimization helper to accept any parameter iterable,
  backpropagate only through the supplied parameters, and select gradient
  clipping per optimization call.
- Optimized SAC action sampling and log-probability calculation with a
  specialized reparameterized Gaussian implementation.
- Improved SAC training efficiency by updating both critics with one backward
  pass and restricting actor optimization to actor parameters.
- Batched soft target-network parameter updates with PyTorch foreach
  operations, and made the hard and soft update helpers internal methods.

## [0.2.3] - 2026-07-16

### Changed

- Replaced the combined `dones` transition field with explicit `terminated`
  and `truncated` fields throughout runners, replay buffers, experiments, and
  learner APIs.

### Fixed

- Fixed DQN, SAC, actor-critic, and PPO bootstrapping at Gymnasium time-limit
  truncations. Truncated episodes are still reset and reported as complete,
  but only true terminations now disable value bootstrapping.

## [0.2.2] - 2026-07-13

### Added

- Added `WarmupController` for sampling random actions before switching to the
  configured controller.
- Added `learning_starts` and `warmup_steps` options to
  `OffPolicyExperimentConfig`.
- Added optional actor regularization to `SACLearner`.

### Changed

- Delayed off-policy updates until the configured number of environment steps
  has been collected.
- Renamed the Gaussian and stochastic controller modules while preserving their
  public imports.
- Expanded algorithm documentation and experiment examples.

## [0.2.1] - 2026-07-06

### Changed

- Updated the package publishing workflow.

## [0.2.0] - 2026-07-06

### Added

- Added on-policy REINFORCE, actor-critic, and PPO learners.
- Added off-policy DQN and SAC learners.
- Added continuous-action support, including Gaussian controllers and replay
  buffer handling.
- Added reusable on-policy and off-policy experiment classes.
- Added runnable examples for the supported algorithms.
- Added `uv`-based development setup instructions.

### Changed

- Reorganized learners and controllers around the on-policy and off-policy
  APIs.
- Improved off-policy batch handling and SAC update efficiency.

### Fixed

- Fixed handling of the last completed episode in off-policy experiments.

## [0.1.1] - 2026-05-31

### Added

- Added the automated PyPI publishing workflow.
- Added repository ownership metadata and expanded documentation.

## [0.1.0] - 2026-05-30

### Added

- Initial release of `drlab`.

[Unreleased]: https://github.com/tomasosarte/drlab/compare/v0.2.15...HEAD
[0.2.15]: https://github.com/tomasosarte/drlab/compare/v0.2.14...v0.2.15
[0.2.14]: https://github.com/tomasosarte/drlab/compare/v0.2.13...v0.2.14
[0.2.13]: https://github.com/tomasosarte/drlab/compare/6ab0196...v0.2.13
[0.2.12]: https://github.com/tomasosarte/drlab/compare/v0.2.11...6ab0196
[0.2.11]: https://github.com/tomasosarte/drlab/compare/v0.2.10...v0.2.11
[0.2.10]: https://github.com/tomasosarte/drlab/compare/v0.2.9...v0.2.10
[0.2.9]: https://github.com/tomasosarte/drlab/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/tomasosarte/drlab/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/tomasosarte/drlab/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/tomasosarte/drlab/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/tomasosarte/drlab/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/tomasosarte/drlab/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/tomasosarte/drlab/compare/daff97e...v0.2.3
[0.2.2]: https://github.com/tomasosarte/drlab/compare/ea2820f...daff97e
[0.2.1]: https://github.com/tomasosarte/drlab/compare/4fbd134...ea2820f
[0.2.0]: https://github.com/tomasosarte/drlab/compare/v0.1.1...4fbd134
[0.1.1]: https://github.com/tomasosarte/drlab/releases/tag/v0.1.1
[0.1.0]: https://github.com/tomasosarte/drlab/tree/af34878
