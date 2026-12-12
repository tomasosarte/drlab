# drlab

A Python library for deep reinforcement learning with PyTorch and Gymnasium.
It includes DQN, SAC, REINFORCE, actor-critic, and PPO.

## Install

Requires Python 3.11 or newer.

```bash
python -m pip install drlab
```

## Run an example

From a checkout of this repository, train DQN on CartPole:

```bash
python examples/dqn_cartpole.py
```

See the [examples](https://github.com/tomasosarte/drlab/tree/main/examples)
for SAC on MetaWorld, other algorithms, and TensorBoard.
The [algorithm and configuration guide](https://github.com/tomasosarte/drlab/blob/main/docs/rl_algorithms.md)
explains how to build your own experiment.

## Develop

```bash
uv sync --extra dev
uv run --extra dev python -m pytest
```

See the [changelog](https://github.com/tomasosarte/drlab/blob/main/CHANGELOG.md)
for release notes.
