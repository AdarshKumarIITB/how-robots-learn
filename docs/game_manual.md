# Game manual

Finish one lap in the lowest adjusted time. The course shape stays the same.
Each new lap samples new cone positions, road grip, and a wet patch.

## Drive

| Key | Action |
| --- | --- |
| **W** or **↑** | Accelerate. In reverse, brake. |
| **S** or **↓** | Brake. Hold at a stop to select reverse. In reverse, accelerate backward. |
| **A/D** or **←/→** | Steer left or right. |
| **R** | Restart with a new track seed. |
| Close the window | Quit. |

The camera follows the car from above. The display shows your speed, gear,
adjusted time, a bird’s-eye sensor view, and lidar beams.

## Score

Add 3 seconds for every cone hit and 1 second for every second off track.
A cone hit knocks the cone away and can push the car back. A barrier hit,
three consecutive seconds off track, or moving more than 25 metres from the
centreline ends the attempt. Manual play also has a 200-second default cap.
The next attempt starts with new conditions.

The tires can only supply so much grip. Heavy braking and sharp steering
compete for it. The wet patch gives the tires less grip, so allow more room to
slow down.

Every manual attempt is recorded under `data/demonstrations/`. Closing or
restarting the game saves the part you drove. See the [recording format](recording_format.md).
