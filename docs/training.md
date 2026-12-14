# How the cars were made

A driving step is one choice of steering and pedal. The policy makes 25
choices per simulated second. The simulator updates the car twice per choice.
A training pass is one example put through the network during learning. The
same example can be used in several passes.

Use Python 3.12 and the model dependencies from the [README](../README.md).
Run these examples from the repository root. The temporary directory holds the
weights and recordings you generate. Keep the same shell for the examples.

```sh
work=$(mktemp -d)
```

## Reinforcement learning

PPO collects drives, measures the reward, and updates the policy. Early
training rewarded progress and penalized failures. Later training changed the
reward and sampled difficult bends more often.

```sh
python3 RL-PPO-Privileged-inputs/src/train.py --config RL-PPO-Privileged-inputs/configs/smoke.yaml --run-dir "$work/priv"
python3 RL-Agent-V1/src/train.py --config RL-Agent-V1/configs/smoke_lidar.yaml --run-dir "$work/lidar"
python3 RL-Agent-V1/src/train.py --config RL-Agent-V1/configs/smoke_picture.yaml --run-dir "$work/picture"
```

Each smoke configuration runs 32 decisions and saves a model plus input
normalisation. To train at the paper’s scale, use the configuration files below
in the same entry points. Intermediate checkpoints come from your own run.
For a fine-tune, set `init_model` to the directory or checkpoint you just
created. Relative `init_model` paths start in the method directory.

| Car | Configuration | Which checkpoint to keep |
| --- | --- | --- |
| Perfect information | `stage1_scratch.yaml`, then `finetune_final.yaml` | Train about 20 million decisions. Keep the 1 million checkpoint from the fine-tune. |
| Lidar | `lidar.yaml`, then `lidar_finetune.yaml` | Start the fine-tune from the 16 million checkpoint. Keep the 1 million checkpoint from the fine-tune. |
| Bird’s-eye picture | `picture.yaml` | Keep the 13 million checkpoint. |

The fine-tune configs keep the longer learning-rate schedules used during
training. Take the checkpoint at the stated step with its matching
`ckpt_vecnormalize_…_steps.pkl` file and the run’s `config.json`. Training uses
multiple simulator environments. The privileged first stage took about eight
hours on the original laptop. The picture policy needs more compute per
decision. The published configs default to CPU. With compatible PyTorch and
Apple hardware, the lidar and picture configs can use `update_device: mps`
for training updates. Training seeds and hardware can change outcomes.

The [privileged car](../RL-PPO-Privileged-inputs/) sees exact simulator facts.
The [lidar car](../RL-Agent-V1/) gets measured ranges, motion readings, and
a small strip of the camera’s wet-road signal. The picture car gets a small
bird’s-eye image and motion readings.

## Imitation from a machine teacher

First let the privileged teacher drive. Then train a student to copy its
steering and pedal. In the plain copying control, the teacher keeps driving.
With DAgger, the student progressively takes more of the controls and the
teacher labels the situations it gets into.

```sh
PYTHONPATH=imitation-learning/distill-dagger python3 -m dd.dagger --set v1_lidar --mode dagger --run smoke --output-dir "$work/dagger" --table "$work/dagger.csv" --stage0-steps 3500 --round-steps 2000 --rounds 1 --probe-steps 0 --score-seeds 30000 --workers 1 --score-workers 1 --torch-threads 1 --no-score-untrained
```

For a full run, use the defaults for sample counts, probe length, and number
of rounds. Use `--mode control` for teacher-only copying, `--set v1_picture`
for the picture student, and `--dev-best` to score the best round on seeds
10000–10099. Run each combination in a new output folder. The full recipe
starts with about 300,000 driving decisions and adds about 150,000 a round,
up to eight rounds. Collection saves complete episodes, so counts can be
slightly higher. The paper’s lidar student used 768,492 decisions and about
26 million training passes, excluding the cost of training the teacher.
Expect hours of work and gigabytes of generated data for full runs.
[Machine-teacher method](../imitation-learning/distill-dagger/)

## Imitation from human driving

Re-drive the compact recordings to obtain the same lidar inputs the trained
car will see. Fit the network to the human steering and pedal commands. The
published clone cuts the final second of crashes and sometimes masks the
lap-progress input during fitting.

```sh
python3 imitation-learning/human-bc/tools_build_replay.py --recordings sample_recordings --out-stem "$work/replay"
python3 imitation-learning/human-bc/train_car.py --name sample --crash-cut plan --mask-lap-share --epochs 1 --replay-stem "$work/replay" --runs "$work/human"
```

Replace `sample_recordings` with `data/demonstrations` to train on your own
drives. Omit the one-epoch limit for the normal training budget. The paper used
122 recordings and 54,088 eligible decisions after filtering. The four
examples here show the format and exercise the training path. The full
historical recording set is required to recreate the published clone. The
included clone can be scored directly.
[Human-cloning method](../imitation-learning/human-bc/)

## Direct weight editing

The editing harness exports the human clone’s network and checks its own
forward pass against the original. The editor writes weight changes and
test-drives the resulting car. In the published edit, the network did no
additional fitting. The editor used about 906,000 test-drive decisions.

```sh
python3 imitation-learning/weight-edit/harness/build.py --replay "$work/replay.npz" --out "$work/weights"
```

The original interactive edit used a separate model through its CLI and a
macOS sandbox. The [weight-edit guide](../imitation-learning/weight-edit/)
explains the source and how it uses the exported weights. A new editing
session depends on access to that editor and can produce a different car.
