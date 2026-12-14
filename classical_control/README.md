# Fixed commands

The car replays 2,046 saved steering and pedal commands without using its
sensors to choose actions. The commands were prepared for one layout and grip
setting. On that road the car completes a clean lap in 40.92 seconds.

```sh
python3 -m classical_control.proof
```

`fixed_road.py` defines the road conditions and `saved_lap_actions.npy` holds
the commands. The proof checks that replay gives the same answer three times.
