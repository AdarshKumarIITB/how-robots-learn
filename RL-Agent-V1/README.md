# Reinforcement learning with lidar and pictures

The lidar car sees 128 range readings and a narrow strip of the camera’s
wet-road signal. The picture car sees a downsampled bird’s-eye view. Both
get motion readings and an odometer. PPO learned separate policies for the
two input sets.

`models/` holds the two policies used in the paper. `src/` contains the
observation wrappers, networks, and shared training code. `configs/` includes
the two main recipes, the lidar fine-tune, and small test configurations.
`runs_table.csv` records the lap checks used to draw the learning curves.

[Watch and play](../README.md) · [Training](../docs/training.md) · [Scores](../docs/reproduce.md)
