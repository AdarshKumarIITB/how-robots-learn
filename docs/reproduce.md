# Reproduce the whitepaper scores

Run the commands from the repository root after installing the model dependencies
listed in the [README](../README.md).

```sh
python3 -m classical_control.proof
python3 docs/reproduce_results.py --workers 1
```

The fixed-road proof replays 2,046 saved steering and pedal commands three times.
It checks for a clean finish and identical telemetry on all three runs. The
figure generator for Section 2 also tries those commands on dynamic seeds
0–99 and checks the grip changes on the fixed road.

The second command drives one lap per car and test set. It loads the shipped
weights and input normalisation data. Pass `--limit 0` to run the complete
sets and compare the measured finish counts and rounded mean times with the
paper. Use `--suite` to run one set. More workers can speed up a full test.
Each lap starts from rest, and the policy uses its mean action without
exploration noise. The scoring tools count finishes and average the adjusted
times of the finishers.

| Suite | Seeds | Cars |
| --- | --- | --- |
| `rl-exam` | 50000–50999 | Privileged RL, lidar RL, and picture RL |
| `teacher-dev` | 10000–10099 | Lidar RL and the two machine-taught students |
| `edit-picking` | 30000–30099 | Original and edited human clone |
| `edit-confirm` | 95000–95999 | Original clone, edited clone, and lidar RL |

Watch either machine-taught student in the game window with the same viewer
used for lidar and picture RL.

```sh
python3 RL-Agent-V1/tools/watch.py --model imitation-learning/distill-dagger/models/lidar --laps 1 --seed 10000
python3 RL-Agent-V1/tools/watch.py --model imitation-learning/distill-dagger/models/picture --laps 1 --seed 10000
```

The [result tables](results/) include the archived RL exam and earlier test
runs. The RL learning curves use each project's `runs_table.csv`. The
[machine-teacher rounds](../imitation-learning/distill-dagger/rounds.csv) and
[human-clone tables](../imitation-learning/human-bc/results/) show the original
experiments. The 100-lap picking set helped select cars, so use the later
1,000-lap sets for the independent comparisons. The machine-teacher and
weight-edit 100-lap comparisons use different seeds.

Driving the saved cars reproduces lap outcomes. The driving steps and training
passes in the paper are counts from the original runs.
