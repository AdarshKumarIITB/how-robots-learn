"""Reward B, the two-stage reward of plan v3 (rl2/orchestra/PLAN_v3.md, section 3c). Built on reward A (rl2/src/reward_a.py).

Units are seconds. The target pace is one lap in 50 s: V_REF = track length / T_TARGET = 844.16 m / 50 s = 16.88 m/s
(reward A priced progress at the expert's pace, 20.64 m/s). Per env step (dt = 0.02 s; training repeats each action
k = 2 times, so one agent step is 0.04 s):

    stage 1: r = dp / V_REF - d_penalty_time - STEER_COST * |steer - prev_steer|                 + terminal
    stage 2: r = dp / V_REF - d_penalty_time - STEER_COST * |steer - prev_steer| - TIME_COST * dt + terminal

    dp        reward A's progress: the change in the game's progress, clipped to +-1 m per step; forward metres count
              only on the track (|e_y| <= 4.8 m), backward metres always count, so cutting through grass never pays
    penalty   the game's own fines, tracked as in reward A (3 s per cone, 1 s per second off the track)
    steer     action[0] clipped to [-1, 1]; prev_steer is the previous step's steer, 0 after reset
    terminal  the table below, chosen by info["termination_reason"]

Kept from reward A without change: the stall rule (net progress under 3 m over the last 3 s ends the episode), the
2-number stall clock added to the observation, the penalty-time tracking, the progress clipping, the on-track rule for
forward progress, and info["termination_reason"].

Constants. Like reward A's they assume k = 2 and a 9 s horizon; if either changes, these must change with it.
  GAMMA_AGENT = gamma(2, 9) = 1 - 2 * 0.02 / 9 = 0.99556 per agent step (rl2/src/gamma.py).
  STALL_AGENT_STEPS = 3 s / 0.04 s = 75: the stall rule fires 75 agent steps after the car stops.
  STALL_FACTOR = 1 / GAMMA_AGENT ** 75 = 1.3967. A cost 75 agent steps away is worth GAMMA_AGENT ** 75 of itself today,
      so a stall that costs CRASH * STALL_FACTOR makes stopping cost what a crash costs, seen from the moment the car
      stops. (Seen from the first parked agent step the stall is 74 steps away, so it costs CRASH / GAMMA_AGENT there:
      5.02 instead of 5 in stage 1. Same convention as rl2/src/reward_a2.py.)
  Stage 1, learn to finish:
      CRASH_1 = 5 for a barrier hit or an off-track exit, STALL_1 = 5 * 1.3967 = 6.98, LAP = 0.
      A crash costs 5, not reward A's 31.9, so creeping along to put off a crash no longer pays.
  Stage 2, learn to be fast:
      CRASH_2 = 15, STALL_2 = 15 * 1.3967 = 20.95, LAP = 0.
      The time cost of driving on forever, discounted, is TIME_COST * 0.04 / (1 - GAMMA_AGENT) = 9.0 exactly. A crash
      must cost more than that, or crashing becomes a way to escape the time cost. 15 > 9.
  Stage 3, finish every lap (added 2026-10-27 after stage 2's first 1M steps):
      CRASH_3 = 50, STALL_3 = 50 * 1.3967 = 69.8, time cost as in stage 2.
      Why: in stage 2 the time cost cancels the progress the car loses by crashing (both are about 1 per second at the
      50 s pace), so a crash costs about 15 + 1, no more than stage 1's 5 + 10 of lost progress. Stage 3 makes a crash
      cost far more than the 1 to 2 s a careful wet corner or a cone strike costs.
  Stage 4, finish every lap, rethought from scratch (2026-10-27, with the user):
      r = dp / V_REF - d_penalty_time + terminal. CRASH_4 = 40, STALL_4 = 40 * 1.3967 = 55.9.
      No time cost: a fixed cost per step lowers the value of every speed by the same amount, so it adds no push for
      speed; it only makes ending the episode (a crash) cheaper. Speed is paid by the discount alone (more metres
      inside the 9 s horizon). No steering cost: at the noise floor it measured 0.053 per second against 0.054
      predicted from the noise alone, so it charged the policy for its own exploration noise.
      Without the time cost a crash also loses about 9 s of progress (about 10), so a crash costs about 50 in all.
  Stage 5, from the independent review (rl2/orchestra/REWARD_REVIEW.md, 2026-10-27):
      r = dp / V_REF - d_penalty_time + terminal. LAP_5 = +9, CRASH_5 = 100, STALL_5 = 100 * 1.3967 = 139.7.
      A fixed time cost c per step equals, for the policy, a bonus c / (1 - gamma) = 9 at every episode end. So stages 2
      and 3 held a hidden lap bonus of 9 (the only push for speed in the last ~100 m of an episode) and a crash discount
      of 9. Stage 5 keeps the bonus as LAP = 9 and drops the discount. Crash 100 (about 110 with the lost future) makes the
      agent refuse more than about 1 % risk to save 1 s, or 3 % to save 3 s (stage 1, at about 15, accepted 7 % and 22 %).
  LAP = 0 in stages 1 to 4: finishing already ends the costs.
  TIME_COST = 1 per second, stage 2 only. At the target pace dp / V_REF cancels it, so a step at the target pace scores 0.
      With no fines, no steering cost and no terminal, the return over T seconds is progress / V_REF - T
      = -(T - 50 s * lap fraction), the game's own score.
  STEER_COST = 0.02 per unit change of the steering command; a swing from full left to full right costs 0.04.
      For scale (computed, not measured): random steering noise of size sigma per agent step changes the command by
      1.128 * sigma on average, which costs 0.02 * 1.128 * sigma * 25 agent steps per second = 0.56 * sigma per second:
      0.21 per second at the starting noise 0.37, 0.056 per second at the floor 0.10. Driving at the target pace earns 1
      per second.

info["reward_terms"] carries progress, penalty, steer, time (0 in stage 1) and terminal; they add up to the reward.
"""
from __future__ import annotations
import numpy as np
from gamma import gamma
from reward_a import RewardA, STALL_S

T_TARGET = 50.0  # s per lap: V_REF = track length / T_TARGET
TIME_COST = 1.0  # reward per second of driving, stage 2 only
STEER_COST = 0.02  # reward per unit change of the steering command
GAMMA_AGENT = gamma(2, 9)  # 0.99556 per 0.04 s agent step
STALL_AGENT_STEPS = int(round(STALL_S / (2 * 0.02)))  # 75
STALL_FACTOR = 1.0 / GAMMA_AGENT ** STALL_AGENT_STEPS  # 1.3967
CRASH_1, CRASH_2, CRASH_3, CRASH_4, CRASH_5 = 5.0, 15.0, 50.0, 40.0, 100.0
STALL_1, STALL_2, STALL_3, STALL_4, STALL_5 = (c * STALL_FACTOR for c in (CRASH_1, CRASH_2, CRASH_3, CRASH_4, CRASH_5))  # 6.98, 20.95, 69.8, 55.9, 139.7
LAP_5 = 9.0
LAP = 0.0

TERMINAL = {1: {"barrier": -CRASH_1, "off_track": -CRASH_1, "stall": -STALL_1, "lap": LAP},
            2: {"barrier": -CRASH_2, "off_track": -CRASH_2, "stall": -STALL_2, "lap": LAP},
            3: {"barrier": -CRASH_3, "off_track": -CRASH_3, "stall": -STALL_3, "lap": LAP},
            4: {"barrier": -CRASH_4, "off_track": -CRASH_4, "stall": -STALL_4, "lap": LAP},
            5: {"barrier": -CRASH_5, "off_track": -CRASH_5, "stall": -STALL_5, "lap": LAP_5}}
TIMED = (2, 3)  # stages with the time cost
STEERED = (1, 2, 3)  # stages with the steering cost


class RewardB(RewardA):
    def __init__(self, env, stage: int):
        if isinstance(stage, bool) or not isinstance(stage, int) or stage not in (1, 2, 3, 4, 5):
            raise ValueError(f"stage must be 1 to 5, got {stage!r}")
        super().__init__(env)
        self.stage = stage
        base = self.env.unwrapped
        self.v_ref = base.track.total_length / T_TARGET  # RewardA.step divides progress by self.v_ref
        self._time = -TIME_COST * base.dt if stage in TIMED else 0.0
        self._steer_cost = STEER_COST if stage in STEERED else 0.0
        self._prev_steer = 0.0

    def reset(self, *, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self._prev_steer = 0.0
        return out

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)  # the env checks the action first
        steer = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        steer_term = -self._steer_cost * abs(steer - self._prev_steer)
        self._prev_steer = steer
        a_terms = info["reward_terms"]
        terms = {"progress": a_terms["progress"], "penalty": a_terms["penalty"], "steer": steer_term,
                 "time": self._time, "terminal": TERMINAL[self.stage].get(info["termination_reason"], 0.0)}
        info["reward_terms"] = terms
        return obs, sum(terms.values()), terminated, truncated, info
