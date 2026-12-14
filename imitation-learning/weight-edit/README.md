# Direct weight editing

The first edit changed a lidar network that had copied human driving. An
AI editor wrote weights for steering and speed rules into the network.
The edit finished 997 of 1,000 confirmation laps, with an average adjusted
time of about 71 seconds. The RL lidar car finished 988 on the same laps at
about 44 seconds.

The scored edit is stored as `edited.zip` beside the [human clone](../human-bc/frozen/cut_1s_mask/).
They use the same configuration and input normalisation. The viewer also
loads the [RL lidar model](../../RL-Agent-V1/) for comparison.

In `harness/`, `build.py` exports the starting policy and checks its
predictions. `edits.py` applies a textual list of weight changes.
`net.py` validates and packages weights, `drive.py` runs test laps, and
`score_final.py` scores a submission. `INPUT_LAYOUT.md` describes the input
columns and network. For a new interactive edit, create the default build
files with `build.py`, then start `turns.py` with a run directory, an editing arm, and an editor.
The driver includes a fake editor for local workflow checks and originally
used a separate CLI for the live experiment. New runs write their own
outputs under the harness.

[Export and check the starting weights](../../docs/training.md#direct-weight-editing) · [Reproduce the scores](../../docs/reproduce.md)
