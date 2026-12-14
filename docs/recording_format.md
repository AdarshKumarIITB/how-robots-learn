# Human driving recordings

Each recording has two files. The compressed `.npz` holds NumPy arrays, and
`_meta.json` holds the column names, time step, and initial world snapshot.
The four [samples](../sample_recordings/) cover a clean finish and three
interrupted attempts. The game writes recordings to `data/demonstrations/`.

One row corresponds to one 0.02-second simulator step. The learned cars normally
make one decision every two simulator steps.

| Field | Meaning |
| --- | --- |
| `step_indices`, `sim_times` | Step and elapsed simulator time. |
| `keys_pressed` | Keys held on that step, in metadata `keys_order`. |
| `actions` | Steering and signed pedal demand sent to the game. |
| `commands` | Physics command, with steering, throttle, brake, and gear. Read `command_labels` for the exact columns. |
| `pre_states`, `post_states` | Car pose and motion immediately before and after the command. |
| `frenet`, `telemetry` | Track-relative position and vehicle readings. Use the labels in the metadata. |
| `terminated`, `truncated`, `termination_reasons` | Whether and why the lap stopped. |

The recorder also stores surface and collision details and, in recordings with
replay data, observation hashes. The compact pair can be re-driven from the
snapshot, which lets the human-training code rebuild the lidar observations.
Live recording can also write larger sensor chunks with lidar and bird’s-eye
arrays. Those chunks are omitted from the samples.

Replay and sensor generation live in
[game/data/recorder.py](../game/data/recorder.py) and
[human-bc/bc/replay.py](../imitation-learning/human-bc/bc/replay.py).
