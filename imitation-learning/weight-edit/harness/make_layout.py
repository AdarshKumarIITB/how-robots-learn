"""Write harness/INPUT_LAYOUT.md, the page the editor is given. Every number in it is read from code or data here.

    python3 harness/make_layout.py
"""
from __future__ import annotations
import json

import numpy as np

import common, geometry, net

C = "RL-Agent-V1/"   # citations are paths from the apex folder

CAR = [  # (meaning, unit, citation) for inputs 0-8
    ("forward speed of the car body", "m/s", "src/obs_valid.py:51,118; game/sensors/telemetry.py:55"),
    ("sideways speed of the car body, left positive", "m/s", "src/obs_valid.py:51,118; game/sensors/telemetry.py:56"),
    ("yaw rate, turning left positive", "rad/s", "src/obs_valid.py:51,118; game/sensors/telemetry.py:57"),
    ("steering angle of the front wheels, left positive (at most 0.4189 rad, about 24 degrees)", "rad", "src/obs_valid.py:51,118; game/dynamics/parameters.py:22"),
    ("forward acceleration", "m/s^2", "src/obs_valid.py:51,118; game/sensors/telemetry.py:59"),
    ("sideways acceleration, left positive", "m/s^2", "src/obs_valid.py:51,118; game/sensors/telemetry.py:60"),
    ("previous pedal: the pedal output of the last decision, after clipping", "-1..1", "game/env/racecar_env.py:444,550; game/sensors/telemetry.py:62"),
    ("previous steer: the steer output of the last decision, after clipping", "-1..1", "src/prev_steer.py:35-40; src/obs_valid.py:119"),
    ("sideslip angle: angle between where the body points and where it moves", "rad", "src/obs_valid.py:120; game/sensors/telemetry.py:63"),
]


def stats_rows():
    norm = net.load_norm()
    x = np.load(common.HUMAN_BC / "data" / "replay.npz")["x"]
    lo, hi = np.quantile(x, 0.01, axis=0), np.quantile(x, 0.99, axis=0)
    scale = np.sqrt(norm["var"] + norm["epsilon"])
    return norm, scale, lo, hi, len(x)


BASELINE_SEEDS = (80000, 80031)


def baseline() -> dict:
    """The rounded clone on 32 practice laps from the line, driven once and kept (the first 32 practice seeds)."""
    path = common.HARNESS / "reference" / "baseline_practice.json"
    if path.is_file(): return json.loads(path.read_text())
    import drive
    base_npz = common.BUILD / "base_rounded.npz"
    runs = [(s, "line") for s in range(BASELINE_SEEDS[0], BASELINE_SEEDS[1] + 1)]
    res = drive.drive({"original": net.model_folder(net.load_npz(base_npz))}, runs, workers=8)["original"]
    recs = sorted((r for r, _ in res), key=lambda r: r["seed"])
    out = {**drive.block(recs), "seeds": f"{BASELINE_SEEDS[0]}-{BASELINE_SEEDS[1]}", "weights": "harness/build/base_rounded.npz", "laps_detail": recs}
    common.write_json(path, out)
    return out


def main():
    import obs_valid as ov
    norm, scale, lo, hi, n_frames = stats_rows()
    g = geometry.facts(); hp = g["hairpin"]
    bl = baseline(); ends = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in bl["ends"].items())
    names = ov.NAMES["v1_lidar"]
    assert len(names) == 174
    angles = np.linspace(-135.0, 135.0, 128)
    rows = []
    for i in range(174):
        if i < 9: what, unit = CAR[i][0], CAR[i][1]
        elif i < 27:
            ago = 1 if i < 18 else 2; j = (i - 9) % 9
            what, unit = f"input {j} ({CAR[j][0].split(':')[0].split(',')[0]}), {ago} decision{'s' if ago > 1 else ''} earlier", CAR[j][1]
        elif i == 27: what, unit = "odometer window fill: share of the last 3 s held so far (0 at a start, 1 after 3 s)", "0..1"
        elif i == 28: what, unit = "metres driven forward in the last 3 s, divided by 3 (clipped)", "0..2"
        elif i == 29: what, unit = "lap share: metres driven since the start, divided by 844.16 (clipped)", "0..1"
        elif i < 158:
            b = i - 30; what, unit = f"lidar beam {b} at {angles[b]:+.1f} degrees: distance to the first road edge, barrier or cone, divided by 80 m (1 = nothing within 80 m)", "0..1"
        else:
            k = i - 158; what, unit = f"wet share of the road picture {5 * k} to {5 * k + 5} m ahead, 8 m either side", "0..1"
        rows.append(f"| {i} | {what} | {unit} | {norm['mean'][i]:.5g} | {scale[i]:.5g} | {lo[i]:.4g} .. {hi[i]:.4g} |")
    fc1 = ("rows 0-127: the 128 outputs of the lidar summary layer; rows 128-157: rescaled inputs 0-29; "
           "rows 158-173: rescaled inputs 158-173 (the same numbers as the input index)")
    bends = "\n".join(f"| {b['from_m']:.1f} | {b['to_m']:.1f} | {b['side']} | {abs(b['turn_deg']):.0f} | {b['tightest_radius_m']} at {b['tightest_at_m']:.1f} m |" for b in g["bends"])
    text = f"""# The car's network: inputs, outputs and the lap

Made by `weight-edit/harness/make_layout.py` on the clone in `imitation-learning/human-bc/frozen/cut_1s_mask/`.
Citations are file:line from the apex folder; `{C}` is left out of the game and src paths below.

## How a decision is made

- The car makes one decision every 0.04 s. Each decision is held for 2 simulator steps of 0.02 s ({C}src/envs.py:170; imitation-learning/human-bc/frozen/cut_1s_mask/config.json:26, k = 2).
- The network reads 174 numbers and gives 2. It drives its mean output. Practice noise is never used here ({C}src/evaluate.py:103).
- Each run starts with the car at rest on the start line, or at a practice start, and ends by itself (see "How a run ends").

## How inputs are rescaled

Every input is rescaled before the network sees it, with fixed numbers stored with the car (imitation-learning/human-bc/frozen/cut_1s_mask/vecnormalize.pkl):

    x[i] = clip((raw[i] - mean[i]) / scale[i], -10, 10),    scale[i] = sqrt(var[i] + 1e-8)

This is SB3's VecNormalize, called at {C}src/evaluate.py:103. The mean and scale of each input are in the table. They cannot be edited.

## The 174 inputs

Raw values, before rescaling. "Human range" is the 1st to 99th percentile over {n_frames:,} recorded human decisions (imitation-learning/human-bc/data/replay.npz).

- 0-8: the car now ({C}src/obs_valid.py:5-8, :112-121). Left is positive for every sideways or turning number ({C}game/dynamics/bicycle_model.py:100, ISO 8855 body frame).
- 9-17 and 18-26: the same 9 numbers one and two decisions earlier. At a start both are copies of the first frame ({C}src/obs_valid.py:173-180, :184).
- 27-29: the odometer. Metres are forward speed times 0.04 s, summed per decision. All three restart at 0 at every start, including a practice start part-way round the lap ({C}src/obs_valid.py:164-183).
- 30-157: 128 lidar beams over 270 degrees, from 135 degrees right (beam 0) to 135 degrees left (beam 127); beams 63 and 64 point almost straight ahead ({C}game/sensors/lidar.py:19-21, :64, :211-213). The road edges the beams hit are the lines 4.0 m either side of the road middle ({C}game/env/track.py:254, :263-264; {C}game/sensors/lidar.py:74-75).
- 158-173: the wet patch ahead, in 16 bands of 5 m, from the road picture's wet channel, 8 m either side of the car ({C}src/wet.py:5-18; {C}game/sensors/bev.py:24-27). The car does not see grip directly.

| Index | What it measures | Unit | Mean | Scale | Human range |
|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

## The 2 outputs

The network's two outputs are clipped to -1..1 and then applied ({C}src/evaluate.py:103; SB3 predict clips a Box action; {C}game/env/racecar_env.py:444).

| Output | Meaning | Range |
|---|---|---|
| 0, steer | target front-wheel angle = steer x 0.4189 rad; positive turns left. The wheels follow with a 0.02 s lag and at most 3.2 rad/s ({C}game/dynamics/bicycle_model.py:315; {C}game/dynamics/parameters.py:22-23, :51) | -1..1 |
| 1, pedal | positive: throttle, up to 8.5 m/s^2 at 1; negative: brake, up to 11.5 m/s^2 at -1. Brake wins over throttle. The car is always in forward gear in these runs ({C}game/dynamics/bicycle_model.py:115-116, :157, :503, :523; {C}game/dynamics/parameters.py:24-25) | -1..1 |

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

- conv(a, convN, stride s, pad p): out[o, t] = convN.b[o] + sum over in channel i and tap k of convN.W[o, i, k] x a_pad[i, s x t + k]. a_pad repeats the first and the last value p times at each end ({C}src/extractors.py:43-48).
- fc1.W rows: {fc1}.
- log_std (2) only sets the spread of practice noise. It has no effect on how the car is scored.
- {net.N_WEIGHTS:,} numbers in all. Checked against the stored model on {n_frames:,} recorded inputs (harness/build/build_report.json).

## The lap

| Fact | Value | Source |
|---|---|---|
| Lap length | {g['lap_length_m']:.2f} m | {C}game/env/track.py:212 (computed by harness/geometry.py) |
| Road | 4.0 m either side of the middle, then a 0.8 m kerb | {C}game/env/track.py:79-80, :93-94 |
| Barrier | about 18 m from the middle, closer on the inside of bends | {C}game/env/track.py:81, :266-268 |
| The hairpin | a {hp['side']} turn of {abs(hp['turn_deg']):.0f} degrees from {hp['from_m']:.1f} m to {hp['to_m']:.2f} m; tightest radius {hp['tightest_radius_m']} m at {hp['tightest_at_m']:.0f} m | harness/geometry.py |
| Before the hairpin | from 0 to 150 m the road is almost straight (no radius under {g['tightest_radius_0_to_150_m']:.0f} m); from 150 m it bends left more and more (down to {g['tightest_radius_150_m_to_hairpin']} m radius before 176.5 m) | harness/geometry.py |
| Sand | from 140 m to 235 m the runoff on the right of the road, the outside of the hairpin, is sand, grip 0.38 | {C}game/env/surface.py:46, :52, :96-103 |
| Grip | tarmac 0.90-1.05, drawn per run | {C}game/env/surface.py:60 |
| Wet patch | starts 80-700 m, 40-70 m long, grip 0.22-0.35, drawn per run; it can lie on the hairpin | {C}game/env/surface.py:61-65 |
| Cones | placed at random per run; hitting one adds 3 s to the lap time and does not end the run | {C}game/env/timing.py:12-14; {C}game/env/racecar_env.py:475-480 |

The bends of the lap, where the road turns tighter than a 50 m radius (harness/geometry.py):

| From, m | To, m | Side | Turn, degrees | Tightest radius, m |
|---|---|---|---|---|
{bends}

Distances along the lap are measured from the start line. "Reached the hairpin" means 178 m (imitation-learning/human-bc/bc/pick.py:6). "Passed the hairpin" means 240 m (imitation-learning/human-bc/bc/cuts.py:21).

## How a run ends

| End | Rule | Source |
|---|---|---|
| lap (finish) | progress from the start reaches the lap length | {C}game/env/racecar_env.py:533, :535 |
| barrier (crash) | the car touches the barrier | {C}game/env/racecar_env.py:471-472, :535 |
| off_track (crash) | more than 4.8 m from the road middle for 3 s in a row (150 simulator steps), or more than 25 m at any time | {C}game/env/racecar_env.py:47, :509, :539-541; {C}src/envs.py:59-72 |
| stall | less than 3 m of net progress over the last 3 s | {C}src/reward_a.py:35, :45, :77-81 |
| step_limit | 80 s (4,000 simulator steps) | {C}src/envs.py:162; {C}game/env/racecar_env.py:542 |

## What the clone does now

Measured by the harness on practice laps {bl['seeds']} from the start line ({bl['laps']} laps, harness/build/baseline_practice.json): {bl['finished']} finished; ends: {ends}. Median forward speed {bl['v100_median']:.1f} m/s at 100 m and {bl['v170_dry_median']:.1f} m/s at 170 m on a dry hairpin ({bl['v170_dry_n']} laps). Mean furthest point {bl['mean_distance_m']:.0f} m.
"""
    out = common.HARNESS / "INPUT_LAYOUT.md"
    out.write_text(text)
    print(f"wrote {out}, {len(text):,} characters")


if __name__ == "__main__":
    main()
