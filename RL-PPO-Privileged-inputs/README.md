# Reinforcement learning with perfect information

This car gets 45 values from the simulator. They include facts such as exact
grip and the shape of the road ahead. It learned through PPO, then practised
again with harder wet-bend starts and a different reward. It also serves as
the machine teacher for the imitation experiments.

`best/` stores the policy, its input statistics, and the settings that define
its observations. `src/` contains the simulator wrappers, training, and
scoring. `configs/` contains the two training stages and a short test recipe. Shared
training and scoring modules live in [RL-Agent-V1/src/](../RL-Agent-V1/src/).

[Watch and play](../README.md) · [Training](../docs/training.md) · [Scores](../docs/reproduce.md)
