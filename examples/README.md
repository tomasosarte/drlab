# Examples

Run these examples from the repository root after installing `drlab`.

## CartPole

Short examples using the high-level experiment wrappers:

```bash
python examples/dqn_cartpole.py
python examples/reinforce_cartpole.py
python examples/actor_critic_cartpole.py
python examples/ppo_cartpole.py
```

Compare drlab and Stable-Baselines3 on the same workload:

```bash
python -m pip install stable-baselines3
python examples/compare_drlab_stable_baselines3.py --steps 10000
```

## MetaWorld

Train SAC on the MetaWorld reach task:

```bash
python -m pip install metaworld
python examples/sac_metaworld.py --task reach --device cuda
```

Use `--device cpu` for CPU training or `--steps` for a shorter run.
To capture action selection on CUDA:

```bash
python examples/sac_metaworld.py --task reach --device cuda --cuda-graph-actions
```

CUDA Graphs require a CUDA-enabled PyTorch build and fixed observation shapes.
Random warmup and learner updates run outside the graph.

To test CUDA Graphs for critic or actor gradients separately:

```bash
python examples/sac_metaworld.py --task reach --device cuda --cuda-graph-critics
python examples/sac_metaworld.py --task reach --device cuda --cuda-graph-actor
```

Pass both flags to capture both gradient computations.

## TensorBoard

TensorBoard logs are written under `runs/examples/`.

```bash
tensorboard --logdir runs/examples
```
