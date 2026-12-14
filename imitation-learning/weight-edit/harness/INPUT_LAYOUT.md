# The car's network: inputs, outputs and the lap

Made by `weight-edit/harness/make_layout.py` on the clone in `imitation-learning/human-bc/frozen/cut_1s_mask/`.
Citations are file:line from the apex folder; `RL-Agent-V1/` is left out of the game and src paths below.

## How a decision is made

- The car makes one decision every 0.04 s. Each decision is held for 2 simulator steps of 0.02 s (RL-Agent-V1/src/envs.py:170; imitation-learning/human-bc/frozen/cut_1s_mask/config.json:26, k = 2).
- The network reads 174 numbers and gives 2. It drives its mean output. Practice noise is never used here (RL-Agent-V1/src/evaluate.py:103).
- Each run starts with the car at rest on the start line, or at a practice start, and ends by itself (see "How a run ends").

## How inputs are rescaled

Every input is rescaled before the network sees it, with fixed numbers stored with the car (imitation-learning/human-bc/frozen/cut_1s_mask/vecnormalize.pkl):

    x[i] = clip((raw[i] - mean[i]) / scale[i], -10, 10),    scale[i] = sqrt(var[i] + 1e-8)

This is SB3's VecNormalize, called at RL-Agent-V1/src/evaluate.py:103. The mean and scale of each input are in the table. They cannot be edited.

## The 174 inputs

Raw values, before rescaling. "Human range" is the 1st to 99th percentile over 58,823 recorded human decisions (imitation-learning/human-bc/data/replay.npz).

- 0-8: the car now (RL-Agent-V1/src/obs_valid.py:5-8, :112-121). Left is positive for every sideways or turning number (RL-Agent-V1/game/dynamics/bicycle_model.py:100, ISO 8855 body frame).
- 9-17 and 18-26: the same 9 numbers one and two decisions earlier. At a start both are copies of the first frame (RL-Agent-V1/src/obs_valid.py:173-180, :184).
- 27-29: the odometer. Metres are forward speed times 0.04 s, summed per decision. All three restart at 0 at every start, including a practice start part-way round the lap (RL-Agent-V1/src/obs_valid.py:164-183).
- 30-157: 128 lidar beams over 270 degrees, from 135 degrees right (beam 0) to 135 degrees left (beam 127); beams 63 and 64 point almost straight ahead (RL-Agent-V1/game/sensors/lidar.py:19-21, :64, :211-213). The road edges the beams hit are the lines 4.0 m either side of the road middle (RL-Agent-V1/game/env/track.py:254, :263-264; RL-Agent-V1/game/sensors/lidar.py:74-75).
- 158-173: the wet patch ahead, in 16 bands of 5 m, from the road picture's wet channel, 8 m either side of the car (RL-Agent-V1/src/wet.py:5-18; RL-Agent-V1/game/sensors/bev.py:24-27). The car does not see grip directly.

| Index | What it measures | Unit | Mean | Scale | Human range |
|---|---|---|---|---|---|
| 0 | forward speed of the car body | m/s | 15.078 | 7.3619 | -3.976 .. 32.76 |
| 1 | sideways speed of the car body, left positive | m/s | -0.30724 | 1.6862 | -10.5 .. 4.598 |
| 2 | yaw rate, turning left positive | rad/s | 0.1152 | 0.3434 | -0.8665 .. 1.281 |
| 3 | steering angle of the front wheels, left positive (at most 0.4189 rad, about 24 degrees) | rad | 0.023307 | 0.095837 | -0.3625 .. 0.4189 |
| 4 | forward acceleration | m/s^2 | 0.87613 | 3.7678 | -10.22 .. 5.492 |
| 5 | sideways acceleration, left positive | m/s^2 | 1.2299 | 3.3899 | -8.048 .. 9.425 |
| 6 | previous pedal: the pedal output of the last decision, after clipping | -1..1 | 0.30614 | 0.57901 | -1 .. 1 |
| 7 | previous steer: the steer output of the last decision, after clipping | -1..1 | 0.05435 | 0.22781 | -0.8657 .. 1 |
| 8 | sideslip angle: angle between where the body points and where it moves | rad | -0.027619 | 0.23865 | -2.918 .. 3.096 |
| 9 | input 0 (forward speed of the car body), 1 decision earlier | m/s | 15.058 | 7.3759 | -3.954 .. 32.76 |
| 10 | input 1 (sideways speed of the car body), 1 decision earlier | m/s | -0.2997 | 1.6555 | -10.44 .. 4.568 |
| 11 | input 2 (yaw rate), 1 decision earlier | rad/s | 0.11411 | 0.34104 | -0.8626 .. 1.281 |
| 12 | input 3 (steering angle of the front wheels), 1 decision earlier | rad | 0.02321 | 0.095674 | -0.3606 .. 0.4189 |
| 13 | input 4 (forward acceleration), 1 decision earlier | m/s^2 | 0.88048 | 3.7636 | -10.22 .. 5.492 |
| 14 | input 5 (sideways acceleration), 1 decision earlier | m/s^2 | 1.2255 | 3.3865 | -8.048 .. 9.425 |
| 15 | input 6 (previous pedal), 1 decision earlier | -1..1 | 0.30595 | 0.57859 | -1 .. 1 |
| 16 | input 7 (previous steer), 1 decision earlier | -1..1 | 0.054126 | 0.22743 | -0.8626 .. 1 |
| 17 | input 8 (sideslip angle), 1 decision earlier | rad | -0.026453 | 0.23903 | -2.918 .. 3.092 |
| 18 | input 0 (forward speed of the car body), 2 decisions earlier | m/s | 15.038 | 7.3906 | -3.908 .. 32.76 |
| 19 | input 1 (sideways speed of the car body), 2 decisions earlier | m/s | -0.29234 | 1.6245 | -10.36 .. 4.537 |
| 20 | input 2 (yaw rate), 2 decisions earlier | rad/s | 0.11303 | 0.33873 | -0.86 .. 1.279 |
| 21 | input 3 (steering angle of the front wheels), 2 decisions earlier | rad | 0.023103 | 0.095497 | -0.3586 .. 0.4189 |
| 22 | input 4 (forward acceleration), 2 decisions earlier | m/s^2 | 0.88477 | 3.7595 | -10.22 .. 5.492 |
| 23 | input 5 (sideways acceleration), 2 decisions earlier | m/s^2 | 1.2207 | 3.3828 | -8.048 .. 9.425 |
| 24 | input 6 (previous pedal), 2 decisions earlier | -1..1 | 0.30573 | 0.57816 | -1 .. 1 |
| 25 | input 7 (previous steer), 2 decisions earlier | -1..1 | 0.053879 | 0.22703 | -0.8569 .. 1 |
| 26 | input 8 (sideslip angle), 2 decisions earlier | rad | -0.025459 | 0.23854 | -2.917 .. 3.084 |
| 27 | odometer window fill: share of the last 3 s held so far (0 at a start, 1 after 3 s) | 0..1 | 0.92533 | 0.21141 | 0.06667 .. 1 |
| 28 | metres driven forward in the last 3 s, divided by 3 (clipped) | 0..2 | 1.8743 | 0.43465 | 0 .. 2 |
| 29 | lap share: metres driven since the start, divided by 844.16 (clipped) | 0..1 | 0.28095 | 0.26177 | 5.134e-05 .. 0.962 |
| 30 | lidar beam 0 at -135.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.078262 | 0.048361 | 0.007613 .. 0.3753 |
| 31 | lidar beam 1 at -132.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.075814 | 0.047532 | 0.007395 .. 0.3861 |
| 32 | lidar beam 2 at -130.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.07348 | 0.04549 | 0.007194 .. 0.3979 |
| 33 | lidar beam 3 at -128.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.071435 | 0.04453 | 0.006987 .. 0.3918 |
| 34 | lidar beam 4 at -126.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.069676 | 0.044114 | 0.006799 .. 0.3907 |
| 35 | lidar beam 5 at -124.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.068136 | 0.044114 | 0.006617 .. 0.3979 |
| 36 | lidar beam 6 at -122.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.066637 | 0.042931 | 0.006458 .. 0.3803 |
| 37 | lidar beam 7 at -120.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.065348 | 0.042355 | 0.006335 .. 0.3691 |
| 38 | lidar beam 8 at -118.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.064112 | 0.040902 | 0.006244 .. 0.3444 |
| 39 | lidar beam 9 at -115.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.06302 | 0.039767 | 0.006154 .. 0.3334 |
| 40 | lidar beam 10 at -113.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.062141 | 0.039783 | 0.006092 .. 0.3432 |
| 41 | lidar beam 11 at -111.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.061453 | 0.04089 | 0.00601 .. 0.3529 |
| 42 | lidar beam 12 at -109.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060779 | 0.041079 | 0.005961 .. 0.3621 |
| 43 | lidar beam 13 at -107.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060241 | 0.041803 | 0.005934 .. 0.3774 |
| 44 | lidar beam 14 at -105.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059798 | 0.042611 | 0.005888 .. 0.3856 |
| 45 | lidar beam 15 at -103.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059511 | 0.044128 | 0.005848 .. 0.399 |
| 46 | lidar beam 16 at -101.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059189 | 0.044226 | 0.005793 .. 0.4132 |
| 47 | lidar beam 17 at -98.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058992 | 0.04472 | 0.005765 .. 0.4282 |
| 48 | lidar beam 18 at -96.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.05894 | 0.045679 | 0.005733 .. 0.4421 |
| 49 | lidar beam 19 at -94.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058898 | 0.046502 | 0.005701 .. 0.4541 |
| 50 | lidar beam 20 at -92.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058884 | 0.046966 | 0.005691 .. 0.4496 |
| 51 | lidar beam 21 at -90.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058969 | 0.047683 | 0.005697 .. 0.444 |
| 52 | lidar beam 22 at -88.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059099 | 0.0481 | 0.005725 .. 0.4389 |
| 53 | lidar beam 23 at -86.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059245 | 0.047918 | 0.00574 .. 0.4512 |
| 54 | lidar beam 24 at -84.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.05946 | 0.048029 | 0.005727 .. 0.4351 |
| 55 | lidar beam 25 at -81.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059778 | 0.048311 | 0.005759 .. 0.4093 |
| 56 | lidar beam 26 at -79.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060055 | 0.047581 | 0.005782 .. 0.403 |
| 57 | lidar beam 27 at -77.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060421 | 0.046921 | 0.005828 .. 0.3812 |
| 58 | lidar beam 28 at -75.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060952 | 0.047005 | 0.005816 .. 0.3787 |
| 59 | lidar beam 29 at -73.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.061493 | 0.046435 | 0.005843 .. 0.3695 |
| 60 | lidar beam 30 at -71.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.062315 | 0.048099 | 0.005892 .. 0.3696 |
| 61 | lidar beam 31 at -69.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.063167 | 0.048868 | 0.005991 .. 0.3721 |
| 62 | lidar beam 32 at -67.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.06405 | 0.049002 | 0.006094 .. 0.3688 |
| 63 | lidar beam 33 at -64.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.065059 | 0.04951 | 0.006155 .. 0.3608 |
| 64 | lidar beam 34 at -62.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.066222 | 0.050296 | 0.006288 .. 0.365 |
| 65 | lidar beam 35 at -60.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.067504 | 0.050685 | 0.006385 .. 0.383 |
| 66 | lidar beam 36 at -58.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.068978 | 0.051336 | 0.006527 .. 0.3962 |
| 67 | lidar beam 37 at -56.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.070605 | 0.052198 | 0.006593 .. 0.4367 |
| 68 | lidar beam 38 at -54.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.072432 | 0.05415 | 0.006734 .. 0.4403 |
| 69 | lidar beam 39 at -52.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.074565 | 0.057479 | 0.006943 .. 0.4484 |
| 70 | lidar beam 40 at -50.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.07694 | 0.061102 | 0.00712 .. 0.4612 |
| 71 | lidar beam 41 at -47.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.07927 | 0.062672 | 0.007325 .. 0.4681 |
| 72 | lidar beam 42 at -45.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.081966 | 0.064804 | 0.00742 .. 0.4774 |
| 73 | lidar beam 43 at -43.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.084894 | 0.06653 | 0.007656 .. 0.4928 |
| 74 | lidar beam 44 at -41.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.088098 | 0.067949 | 0.00791 .. 0.5098 |
| 75 | lidar beam 45 at -39.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.091632 | 0.06854 | 0.008212 .. 0.5401 |
| 76 | lidar beam 46 at -37.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.09556 | 0.068781 | 0.008541 .. 0.5389 |
| 77 | lidar beam 47 at -35.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.099995 | 0.069867 | 0.00878 .. 0.5217 |
| 78 | lidar beam 48 at -33.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.10518 | 0.072217 | 0.009105 .. 0.5399 |
| 79 | lidar beam 49 at -30.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.11124 | 0.076205 | 0.009438 .. 0.5656 |
| 80 | lidar beam 50 at -28.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.11806 | 0.07977 | 0.0099 .. 0.5753 |
| 81 | lidar beam 51 at -26.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.12625 | 0.08448 | 0.01034 .. 0.5858 |
| 82 | lidar beam 52 at -24.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.13542 | 0.088513 | 0.01073 .. 0.6007 |
| 83 | lidar beam 53 at -22.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.14649 | 0.093508 | 0.01124 .. 0.6282 |
| 84 | lidar beam 54 at -20.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.15929 | 0.099079 | 0.01181 .. 0.6274 |
| 85 | lidar beam 55 at -18.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.17457 | 0.10599 | 0.01245 .. 0.6716 |
| 86 | lidar beam 56 at -15.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.1928 | 0.11415 | 0.01307 .. 0.7196 |
| 87 | lidar beam 57 at -13.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.21513 | 0.12279 | 0.01372 .. 0.812 |
| 88 | lidar beam 58 at -11.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.24359 | 0.13376 | 0.01455 .. 0.8727 |
| 89 | lidar beam 59 at -9.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.28134 | 0.14996 | 0.01533 .. 0.9213 |
| 90 | lidar beam 60 at -7.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.33414 | 0.17723 | 0.01591 .. 0.9707 |
| 91 | lidar beam 61 at -5.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.42362 | 0.24645 | 0.01645 .. 1 |
| 92 | lidar beam 62 at -3.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.53572 | 0.34706 | 0.01699 .. 1 |
| 93 | lidar beam 63 at -1.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.56724 | 0.35675 | 0.0173 .. 1 |
| 94 | lidar beam 64 at +1.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.57367 | 0.35216 | 0.01701 .. 1 |
| 95 | lidar beam 65 at +3.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.48125 | 0.26322 | 0.01672 .. 1 |
| 96 | lidar beam 66 at +5.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.39509 | 0.1976 | 0.01617 .. 1 |
| 97 | lidar beam 67 at +7.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.34056 | 0.1724 | 0.01535 .. 0.9086 |
| 98 | lidar beam 68 at +9.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.30445 | 0.16959 | 0.01459 .. 0.8576 |
| 99 | lidar beam 69 at +11.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.27675 | 0.17205 | 0.01358 .. 0.8296 |
| 100 | lidar beam 70 at +13.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.2529 | 0.17432 | 0.01271 .. 0.8226 |
| 101 | lidar beam 71 at +15.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.22745 | 0.16948 | 0.01219 .. 0.809 |
| 102 | lidar beam 72 at +18.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.20347 | 0.16068 | 0.01147 .. 0.7992 |
| 103 | lidar beam 73 at +20.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.18309 | 0.15086 | 0.01075 .. 0.7931 |
| 104 | lidar beam 74 at +22.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.16243 | 0.13424 | 0.01025 .. 0.7752 |
| 105 | lidar beam 75 at +24.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.14646 | 0.12084 | 0.009734 .. 0.7206 |
| 106 | lidar beam 76 at +26.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.13252 | 0.10726 | 0.009203 .. 0.6637 |
| 107 | lidar beam 77 at +28.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.12217 | 0.10046 | 0.008832 .. 0.6445 |
| 108 | lidar beam 78 at +30.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.11318 | 0.093873 | 0.008437 .. 0.6238 |
| 109 | lidar beam 79 at +33.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.10621 | 0.090923 | 0.008088 .. 0.5886 |
| 110 | lidar beam 80 at +35.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.10029 | 0.089929 | 0.007755 .. 0.5745 |
| 111 | lidar beam 81 at +37.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.094956 | 0.087173 | 0.007438 .. 0.5723 |
| 112 | lidar beam 82 at +39.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.090158 | 0.084019 | 0.007139 .. 0.5656 |
| 113 | lidar beam 83 at +41.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.085955 | 0.081926 | 0.006963 .. 0.5528 |
| 114 | lidar beam 84 at +43.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.08201 | 0.078856 | 0.006722 .. 0.5512 |
| 115 | lidar beam 85 at +45.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.078654 | 0.076716 | 0.00651 .. 0.5311 |
| 116 | lidar beam 86 at +47.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.07587 | 0.075598 | 0.006379 .. 0.514 |
| 117 | lidar beam 87 at +50.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.073299 | 0.074433 | 0.006211 .. 0.5164 |
| 118 | lidar beam 88 at +52.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.071001 | 0.073318 | 0.00604 .. 0.5241 |
| 119 | lidar beam 89 at +54.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.068734 | 0.071839 | 0.005931 .. 0.5232 |
| 120 | lidar beam 90 at +56.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.066691 | 0.06928 | 0.005791 .. 0.5171 |
| 121 | lidar beam 91 at +58.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.064861 | 0.067593 | 0.00567 .. 0.5101 |
| 122 | lidar beam 92 at +60.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.063419 | 0.066923 | 0.005539 .. 0.5165 |
| 123 | lidar beam 93 at +62.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.061969 | 0.06537 | 0.005464 .. 0.5171 |
| 124 | lidar beam 94 at +64.8 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060624 | 0.063703 | 0.005401 .. 0.5014 |
| 125 | lidar beam 95 at +67.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059351 | 0.061965 | 0.005296 .. 0.5028 |
| 126 | lidar beam 96 at +69.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058334 | 0.060872 | 0.005217 .. 0.4924 |
| 127 | lidar beam 97 at +71.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.057637 | 0.060927 | 0.00516 .. 0.4646 |
| 128 | lidar beam 98 at +73.3 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.057046 | 0.060963 | 0.005104 .. 0.4555 |
| 129 | lidar beam 99 at +75.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.056534 | 0.061025 | 0.00504 .. 0.4552 |
| 130 | lidar beam 100 at +77.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.056134 | 0.061105 | 0.004989 .. 0.4515 |
| 131 | lidar beam 101 at +79.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055749 | 0.061235 | 0.004953 .. 0.4482 |
| 132 | lidar beam 102 at +81.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055539 | 0.061948 | 0.004945 .. 0.448 |
| 133 | lidar beam 103 at +84.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055344 | 0.062054 | 0.004911 .. 0.4368 |
| 134 | lidar beam 104 at +86.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.0552 | 0.061809 | 0.00491 .. 0.4419 |
| 135 | lidar beam 105 at +88.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055174 | 0.061951 | 0.004913 .. 0.4461 |
| 136 | lidar beam 106 at +90.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055112 | 0.06128 | 0.0049 .. 0.4511 |
| 137 | lidar beam 107 at +92.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055048 | 0.05952 | 0.004915 .. 0.4479 |
| 138 | lidar beam 108 at +94.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055158 | 0.059241 | 0.004933 .. 0.4393 |
| 139 | lidar beam 109 at +96.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055294 | 0.058419 | 0.004977 .. 0.4431 |
| 140 | lidar beam 110 at +98.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.055623 | 0.058618 | 0.005021 .. 0.4381 |
| 141 | lidar beam 111 at +101.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.056003 | 0.058401 | 0.005068 .. 0.4312 |
| 142 | lidar beam 112 at +103.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.056448 | 0.05789 | 0.005081 .. 0.4252 |
| 143 | lidar beam 113 at +105.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.056966 | 0.057531 | 0.005124 .. 0.4238 |
| 144 | lidar beam 114 at +107.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.057606 | 0.057678 | 0.005221 .. 0.4254 |
| 145 | lidar beam 115 at +109.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.058338 | 0.057709 | 0.005264 .. 0.4302 |
| 146 | lidar beam 116 at +111.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.059368 | 0.059236 | 0.005341 .. 0.4539 |
| 147 | lidar beam 117 at +113.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.060232 | 0.059361 | 0.005417 .. 0.4582 |
| 148 | lidar beam 118 at +115.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.061358 | 0.060165 | 0.005496 .. 0.4692 |
| 149 | lidar beam 119 at +118.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.062912 | 0.0624 | 0.005621 .. 0.4891 |
| 150 | lidar beam 120 at +120.1 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.064579 | 0.064051 | 0.005791 .. 0.5177 |
| 151 | lidar beam 121 at +122.2 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.066202 | 0.065077 | 0.005921 .. 0.5259 |
| 152 | lidar beam 122 at +124.4 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.068011 | 0.066372 | 0.00607 .. 0.5308 |
| 153 | lidar beam 123 at +126.5 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.070375 | 0.069657 | 0.006213 .. 0.5479 |
| 154 | lidar beam 124 at +128.6 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.072915 | 0.07236 | 0.006376 .. 0.5894 |
| 155 | lidar beam 125 at +130.7 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.075652 | 0.075218 | 0.006563 .. 0.5373 |
| 156 | lidar beam 126 at +132.9 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.078568 | 0.077793 | 0.006816 .. 0.5425 |
| 157 | lidar beam 127 at +135.0 degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m) | 0..1 | 0.082139 | 0.08292 | 0.007049 .. 0.5784 |
| 158 | wet share of the road picture 0 to 5 m ahead, 8 m either side | 0..1 | 0.042967 | 0.14302 | 0 .. 0.5625 |
| 159 | wet share of the road picture 5 to 10 m ahead, 8 m either side | 0..1 | 0.044057 | 0.14493 | 0 .. 0.575 |
| 160 | wet share of the road picture 10 to 15 m ahead, 8 m either side | 0..1 | 0.042991 | 0.14348 | 0 .. 0.575 |
| 161 | wet share of the road picture 15 to 20 m ahead, 8 m either side | 0..1 | 0.039624 | 0.13727 | 0 .. 0.5625 |
| 162 | wet share of the road picture 20 to 25 m ahead, 8 m either side | 0..1 | 0.036147 | 0.1318 | 0 .. 0.5625 |
| 163 | wet share of the road picture 25 to 30 m ahead, 8 m either side | 0..1 | 0.032556 | 0.12402 | 0 .. 0.5625 |
| 164 | wet share of the road picture 30 to 35 m ahead, 8 m either side | 0..1 | 0.027789 | 0.11143 | 0 .. 0.5625 |
| 165 | wet share of the road picture 35 to 40 m ahead, 8 m either side | 0..1 | 0.022675 | 0.098872 | 0 .. 0.55 |
| 166 | wet share of the road picture 40 to 45 m ahead, 8 m either side | 0..1 | 0.018453 | 0.089522 | 0 .. 0.5375 |
| 167 | wet share of the road picture 45 to 50 m ahead, 8 m either side | 0..1 | 0.015022 | 0.081938 | 0 .. 0.525 |
| 168 | wet share of the road picture 50 to 55 m ahead, 8 m either side | 0..1 | 0.013002 | 0.077247 | 0 .. 0.525 |
| 169 | wet share of the road picture 55 to 60 m ahead, 8 m either side | 0..1 | 0.011996 | 0.07455 | 0 .. 0.5125 |
| 170 | wet share of the road picture 60 to 65 m ahead, 8 m either side | 0..1 | 0.011509 | 0.073353 | 0 .. 0.5125 |
| 171 | wet share of the road picture 65 to 70 m ahead, 8 m either side | 0..1 | 0.011392 | 0.073151 | 0 .. 0.5125 |
| 172 | wet share of the road picture 70 to 75 m ahead, 8 m either side | 0..1 | 0.011636 | 0.074256 | 0 .. 0.5125 |
| 173 | wet share of the road picture 75 to 80 m ahead, 8 m either side | 0..1 | 0.012536 | 0.07709 | 0 .. 0.525 |

## The 2 outputs

The network's two outputs are clipped to -1..1 and then applied (RL-Agent-V1/src/evaluate.py:103; SB3 predict clips a Box action; RL-Agent-V1/game/env/racecar_env.py:444).

| Output | Meaning | Range |
|---|---|---|
| 0, steer | target front-wheel angle = steer x 0.4189 rad; positive turns left. The wheels follow with a 0.02 s lag and at most 3.2 rad/s (RL-Agent-V1/game/dynamics/bicycle_model.py:315; RL-Agent-V1/game/dynamics/parameters.py:22-23, :51) | -1..1 |
| 1, pedal | positive: throttle, up to 8.5 m/s^2 at 1; negative: brake, up to 11.5 m/s^2 at -1. Brake wins over throttle. The car is always in forward gear in these runs (RL-Agent-V1/game/dynamics/bicycle_model.py:115-116, :157, :503, :523; RL-Agent-V1/game/dynamics/parameters.py:24-25) | -1..1 |

## The network

Tensor names are those of the weight dump and the edit language. Dense W tensors are (inputs x outputs).

    L  = x[30:158]                                   the 128 rescaled lidar inputs, as 1 channel of length 128
    c1 = relu(conv(L,  conv1, stride 2, pad 2))      16 channels x 64
    c2 = relu(conv(c1, conv2, stride 2, pad 2))      32 channels x 32
    c3 = relu(conv(c2, conv3, stride 2, pad 1))      32 channels x 16
    z  = relu(flat(c3) @ lidar.W + lidar.b)          128; flat index = channel x 16 + position
    u  = [z, x[0:30], x[158:174]]                    174
    h1 = tanh(u @ fc1.W + fc1.b)                     256
    h2 = tanh(h1 @ fc2.W + fc2.b)                    256
    out = h2 @ head.W + head.b                       2: steer, pedal (then clipped to -1..1)

- conv(a, convN, stride s, pad p): out[o, t] = convN.b[o] + sum over in channel i and tap k of convN.W[o, i, k] x a_pad[i, s x t + k]. a_pad repeats the first and the last value p times at each end (RL-Agent-V1/src/extractors.py:43-48).
- fc1.W rows: rows 0-127: the 128 outputs of the lidar summary layer; rows 128-157: rescaled inputs 0-29; rows 158-173: rescaled inputs 158-173 (the same numbers as the input index).
- log_std (2) only sets the spread of practice noise. It has no effect on how the car is scored.
- 182,564 numbers in all. Checked against the stored model on 58,823 recorded inputs (harness/build/build_report.json).

## The lap

| Fact | Value | Source |
|---|---|---|
| Lap length | 844.16 m | RL-Agent-V1/game/env/track.py:212 (computed by harness/geometry.py) |
| Road | 4.0 m either side of the middle, then a 0.8 m kerb | RL-Agent-V1/game/env/track.py:79-80, :93-94 |
| Barrier | about 18 m from the middle, closer on the inside of bends | RL-Agent-V1/game/env/track.py:81, :266-268 |
| The hairpin | a left turn of 168 degrees from 176.5 m to 230.75 m; tightest radius 14.6 m at 182 m | harness/geometry.py |
| Before the hairpin | from 0 to 150 m the road is almost straight (no radius under 420 m); from 150 m it bends left more and more (down to 52.8 m radius before 176.5 m) | harness/geometry.py |
| Sand | from 140 m to 235 m the runoff on the right of the road, the outside of the hairpin, is sand, grip 0.38 | RL-Agent-V1/game/env/surface.py:46, :52, :96-103 |
| Grip | tarmac 0.90-1.05, drawn per run | RL-Agent-V1/game/env/surface.py:60 |
| Wet patch | starts 80-700 m, 40-70 m long, grip 0.22-0.35, drawn per run; it can lie on the hairpin | RL-Agent-V1/game/env/surface.py:61-65 |
| Cones | placed at random per run; hitting one adds 3 s to the lap time and does not end the run | RL-Agent-V1/game/env/timing.py:12-14; RL-Agent-V1/game/env/racecar_env.py:475-480 |

The bends of the lap, where the road turns tighter than a 50 m radius (harness/geometry.py):

| From, m | To, m | Side | Turn, degrees | Tightest radius, m |
|---|---|---|---|---|
| 176.5 | 230.8 | left | 168 | 14.6 at 182.0 m |
| 280.0 | 290.8 | right | 20 | 23.6 at 286.5 m |
| 299.0 | 321.8 | left | 45 | 25.6 at 303.0 m |
| 331.0 | 348.0 | right | 27 | 28.0 at 334.2 m |
| 718.2 | 742.5 | left | 31 | 40.3 at 732.0 m |
| 773.0 | 788.0 | left | 23 | 31.4 at 785.5 m |
| 797.2 | 823.5 | right | 79 | 11.1 at 806.8 m |

Distances along the lap are measured from the start line. "Reached the hairpin" means 178 m (imitation-learning/human-bc/bc/pick.py:6). "Passed the hairpin" means 240 m (imitation-learning/human-bc/bc/cuts.py:21).

## How a run ends

| End | Rule | Source |
|---|---|---|
| lap (finish) | progress from the start reaches the lap length | RL-Agent-V1/game/env/racecar_env.py:533, :535 |
| barrier (crash) | the car touches the barrier | RL-Agent-V1/game/env/racecar_env.py:471-472, :535 |
| off_track (crash) | more than 4.8 m from the road middle for 3 s in a row (150 simulator steps), or more than 25 m at any time | RL-Agent-V1/game/env/racecar_env.py:47, :509, :539-541; RL-Agent-V1/src/envs.py:59-72 |
| stall | less than 3 m of net progress over the last 3 s | RL-Agent-V1/src/reward_a.py:35, :45, :77-81 |
| step_limit | 80 s (4,000 simulator steps) | RL-Agent-V1/src/envs.py:162; RL-Agent-V1/game/env/racecar_env.py:542 |

## What the clone does now

Measured by the harness on practice laps 80000-80031 from the start line (32 laps, harness/build/baseline_practice.json): 0 finished; ends: barrier 32. Median forward speed 27.7 m/s at 100 m and 36.9 m/s at 170 m on a dry hairpin (25 laps). Mean furthest point 190 m.
