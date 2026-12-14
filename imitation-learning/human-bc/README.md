# Cloning human driving

The replay tool re-drives recordings at 50 simulator steps per second. It
reconstructs the lidar policy’s inputs at 25 decisions per second. The
trainer fits the human steering and pedal. It holds out whole recordings
when measuring prediction error.

The saved policy is in `frozen/cut_1s_mask/`. Training removed the final
second before each crash and masked the lap-progress input on some training
examples. The policy still carried too much speed into the hairpin and
finished zero of 100 picking laps. The weight-edit experiment started from
this policy.

[Train from recordings](../../docs/training.md#imitation-from-human-driving) · [Recording format](../../docs/recording_format.md) · [Scores](../../docs/reproduce.md)
