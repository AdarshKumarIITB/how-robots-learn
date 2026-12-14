"""Reward C, "seconds against the car's own pace" (independent review, rl2/orchestra/REWARD_REVIEW.md section 7; chosen by
the user 2026-10-27). Built on reward A (rl2/src/reward_a.py) like reward B.

Per env step (dt = 0.02 s; training repeats each action k = 2 times, so one agent step is 0.04 s):

    r = dp / V_PACE - TIME_COST * dt - d_penalty_time + terminal

    dp        reward A's progress: the change in the game's progress, clipped to +-1 m per step; forward metres count
              only on the track (|e_y| <= 4.8 m), backward metres always count, so cutting through grass never pays
    penalty   the game's own fines (3 s per cone, 1 s per second off the track)
    terminal  crash (barrier, or 3 s off the track) -CRASH, stall -STALL, lap 0

Constants.
  V_PACE = 844.16 m / 41.18 s = 20.5 m/s: the speed the car actually drives (mean raw lap of the 98 finishers of seed 21's
      stage-1 final model on picking laps 30000-30099, rl2/runs/20261027T032422Z-v3s21/sel/final_n100_30000.json). At this
      rate a metre is worth exactly the time it takes, so driving on at the car's own pace scores 0, 1 s lost costs about
      1, a cone 3, and the crash costs exactly its terminal. Re-derive it if the pace changes by more than 10 %.
  TIME_COST = 1 per second: the objective is the shortest time. Over a lap the reward sums to 41.18 - adjusted lap time.
  CRASH = 100: the agent then accepts at most about 1 % failure risk to gain 1 s, 3 % to avoid a 3 s cone.
  STALL = 100 / gamma^75 = 139.7: stopping costs what a crash costs, seen from the moment the car stops (as in reward B).
  No steering cost: at the noise floor it charged only the exploration noise (measured 0.053/s, predicted 0.052/s).
Kept from reward A without change: the stall rule, the stall clock in the observation, penalty tracking, progress clipping,
the on-track rule for forward progress, and info["termination_reason"].
info["reward_terms"] carries progress, time, penalty and terminal; they add up to the reward.
"""
from __future__ import annotations
from gamma import gamma
from reward_a import RewardA, STALL_S

T_PACE = 41.18  # s, measured raw lap time of the starting model
TIME_COST = 1.0  # reward per second of driving
GAMMA_AGENT = gamma(2, 9)  # 0.99556 per 0.04 s agent step
STALL_AGENT_STEPS = int(round(STALL_S / (2 * 0.02)))  # 75
CRASH = 100.0
STALL = CRASH / GAMMA_AGENT ** STALL_AGENT_STEPS  # 139.7
TERMINAL = {"barrier": -CRASH, "off_track": -CRASH, "stall": -STALL, "lap": 0.0}


class RewardC(RewardA):
    def __init__(self, env, t_pace: float = T_PACE):
        """t_pace: the car's own raw lap time in seconds (default 41.18, the privileged car). RL Agent V1 sets it per car through
        the reward name "C@<seconds>" (src/envs.py); formula and source in analysis/reward_finetune/REVIEW.md."""
        if isinstance(t_pace, bool) or not isinstance(t_pace, (int, float)) or not 30.0 <= float(t_pace) <= 80.0:
            raise ValueError(f"t_pace must be a lap time in seconds between 30 and 80, got {t_pace!r}")
        super().__init__(env)
        base = self.env.unwrapped
        self.t_pace = float(t_pace)
        self.v_ref = base.track.total_length / self.t_pace  # RewardA.step divides progress by self.v_ref
        self._time = -TIME_COST * base.dt

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        a_terms = info["reward_terms"]
        terms = {"progress": a_terms["progress"], "time": self._time, "penalty": a_terms["penalty"],
                 "terminal": TERMINAL.get(info["termination_reason"], 0.0)}
        info["reward_terms"] = terms
        return obs, sum(terms.values()), terminated, truncated, info
