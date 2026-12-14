# Learning from a machine teacher

The privileged PPO car drives or labels each example. The student gets its
own sensor view and learns to predict the teacher’s steering and pedal.
The teacher drives with added action noise on half its initial episodes,
giving the student examples of recovery.

`dd/collect.py` gathers episodes. `dd/teacher.py` generates the labels.
`dd/clone.py` fits the network. `dd/dagger.py` runs the rounds. In early DAgger
rounds, actions sometimes come from the teacher. Later rounds use the student
for driving and the teacher for labels. The plain copying controls use
teacher-driven examples throughout.

`models/` contains the best saved lidar and picture controls. `rounds.csv`
records the scores by training round. The reported lidar control finished
95/100 on seeds 10000–10099. The DAgger lidar student finished 92/100 on those
seeds. The picture control finished 99/100.

[Train a student](../../docs/training.md#imitation-from-a-machine-teacher) · [Score the saved students](../../docs/reproduce.md)
