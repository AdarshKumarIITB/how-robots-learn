# How Robots Learn

Apex is a small racing game that shows four ways to make a car drive itself.
The road stays the same, while the cones, wet patch, and grip change each lap.
The whitepaper compares fixed commands, reinforcement learning, imitation, and direct edits to a neural network.

[Read the whitepaper](https://adarshkumariitb.github.io/how-robots-learn/) · [Play in your browser](https://adarshkumariitb.github.io/how-robots-learn/play/)

## Play on your computer

Use Python 3.12. From the repository root, run these two commands.

```sh
python3 -m pip install -r requirements.txt
python3 -m game.run_manual
```

Use **W** or **↑** to accelerate, **S** or **↓** to brake, and **A/D** or
**←/→** to steer. Hold the brake at a stop to select reverse. Press **R**
to start a new lap, or close the window to quit.

Your score is elapsed time plus **3 seconds per cone hit** plus **1 second
per second off the road**. A barrier hit or three consecutive seconds off the
road ends the attempt. [Game manual](docs/game_manual.md)

## Watch the trained cars

Install the model dependencies once. The commands below show one attempt on a
known track so you can compare the cars. Remove the lap limit to keep watching.
Add `--headless` to print the results without a game window.

```sh
python3 -m pip install -r requirements-training.txt
python3 RL-PPO-Privileged-inputs/tools/watch.py --laps 1 --seed 50000
python3 RL-Agent-V1/tools/watch.py --car lidar --laps 1 --seed 50000
python3 RL-Agent-V1/tools/watch.py --car picture --laps 1 --seed 50000
python3 imitation-learning/weight-edit/watch.py --car edited --laps 1 --seed 95000
python3 imitation-learning/weight-edit/watch.py --car clone --laps 1 --seed 95000
python3 imitation-learning/weight-edit/watch.py --car rl --laps 1 --seed 95000
```

The last three commands compare the edited human clone, the original human
clone, and the reinforcement-learning lidar car on the same track. The
[results guide](docs/reproduce.md) also covers the two machine-taught cars.

## Headline results

Times are the average adjusted score for completed laps, except for the single
fixed-road replay. Each seed set is a different collection of laps.

| Car | Test | Finished | Adjusted time |
| --- | --- | ---: | ---: |
| Fixed commands | Road the commands were written for | 1/1 | 40.9 s |
| Fixed commands | New laps | 0/100 | — |
| RL with perfect information | RL exam | 956/1,000 | 43.2 s |
| RL lidar | RL exam | 987/1,000 | 44.1 s |
| RL bird’s-eye picture | RL exam | 959/1,000 | 43.0 s |
| RL lidar | Machine-teacher comparison | 99/100 | 44.5 s |
| Machine-taught lidar | Machine-teacher comparison | 95/100 | 44.3 s |
| Machine-taught picture | Machine-teacher comparison | 99/100 | — |
| Human clone | Weight-edit comparison | 0/100 | — |
| Edited human clone | Weight-edit comparison | 100/100 | 71.1 s |
| Edited human clone | Weight-edit confirmation | 997/1,000 | 71 s |
| RL lidar | Weight-edit confirmation | 988/1,000 | 44 s |

## Repository map

| Folder | Contents |
| --- | --- |
| [game/](game/) | Driving game, physics, sensors, and recorder. |
| [classical_control/](classical_control/) | Fixed commands and a replay check. |
| [RL-PPO-Privileged-inputs/](RL-PPO-Privileged-inputs/) | PPO with perfect simulator information, including the teacher model. |
| [RL-Agent-V1/](RL-Agent-V1/) | PPO with lidar or a bird’s-eye picture, with both saved cars. |
| [imitation-learning/distill-dagger/](imitation-learning/distill-dagger/) | Learn from a machine teacher. |
| [imitation-learning/human-bc/](imitation-learning/human-bc/) | Learn from recorded human driving. |
| [imitation-learning/weight-edit/](imitation-learning/weight-edit/) | Change network weights directly and test the resulting car. |
| [sample_recordings/](sample_recordings/) | Four compact human drives. |
| [docs/](docs/) | [Training guide](docs/training.md), [reproducing results](docs/reproduce.md), and [recording format](docs/recording_format.md). |
| [figure_sources/](figure_sources/) and [site/](site/) | Figure generators and the whitepaper site. |
| [web/](web/) | Source for the browser game served from `site/play/`. |
| [tests/](tests/) | Simulator and recording checks. |

The training directories keep their original names because scripts and
saved models rely on their module layout. They share the simulator in `game/`.

## Cite and reuse

Kumar, Adarsh. (2026). *How Robots Learn: lessons from a racing game*. [Whitepaper](https://adarshkumariitb.github.io/how-robots-learn/)

Code is under the [MIT licence](LICENSE). The whitepaper text and figures are
under [CC BY 4.0](LICENSE-whitepaper.md).
