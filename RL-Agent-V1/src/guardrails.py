"""Training guardrails: measure what the policy is learning to do, and raise named alarms.

BehaviorCallback logs, per PPO rollout, into progress.csv and one line of behavior.jsonl:
  behavior/*   action and motion statistics over the rollout's agent steps
               (throttle/brake/coast fractions, mean u_long, mean |steer|, mean speed, idle and off-track fractions)
  episode/*    over the last `window` finished episodes: progress, cones, off-track seconds, adjusted time,
               and end-reason fractions (lap, barrier, off_track, stall, step_limit)
  reward/*     per-agent-step mean of each reward component in info["reward_terms"]
  policy/std   mean action std of the Gaussian policy; with gSDE the actual action std (not the noise-weight std,
               which is logged as policy/std_sde_weights; policy/action_sat_frac = share of |mean action| > 1)
Alarms go to alerts.jsonl (and the logger as guard/alarm_<NAME> = 1) when a condition holds for
`patience` consecutive rollouts after `min_steps`:
  IDLE_COLLAPSE        idle fraction (speed < 0.5 m/s) > 0.7
  BRAKE_DOMINANT       brake fraction > 0.7
  PROGRESS_REGRESSION  episode progress mean < 50% of its best so far (best >= 20 m)
  EARLY_EXIT           > 80% of episodes end in barrier/off_track with mean length < 15 s
  STD_COLLAPSE         policy std < 0.15 while no episode finishes
  ACTION_SATURATION    gSDE only: policy/action_sat_frac > 0.8 (mean action beyond the clip, bang-bang) while no episode finishes
With stop_on in the config (a list of alarm names), training stops when one of them fires.
"""
from __future__ import annotations
import collections, json, pathlib
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

IDLE_SPEED = 0.5  # m/s
PEDAL_DEADBAND = 0.05  # |u_long| below this counts as coasting
END_REASONS = ("lap", "barrier", "off_track", "stall", "step_limit")  # stall: rl2/src/reward_a.py
ALARMS = ("IDLE_COLLAPSE", "BRAKE_DOMINANT", "PROGRESS_REGRESSION", "EARLY_EXIT", "STD_COLLAPSE", "ACTION_SATURATION")


class BehaviorCallback(BaseCallback):
    def __init__(self, run_dir, dt_agent: float, window: int = 100, min_steps: int = 100_000,
                 patience: int = 3, stop_on=()):
        super().__init__()
        self.run_dir = pathlib.Path(run_dir); self.dt_agent = float(dt_agent)
        self.min_steps, self.patience = int(min_steps), int(patience)
        unknown = set(stop_on) - set(ALARMS)
        if unknown: raise ValueError(f"unknown alarms in stop_on: {sorted(unknown)}")
        self.stop_on = set(stop_on)
        self.episodes = collections.deque(maxlen=window)
        self.best_progress = 0.0
        self.streak = {name: 0 for name in ALARMS}
        self.active = set()
        self._stop = False
        self.ep_len = None  # per-env agent steps of the running episode; spans rollouts
        self._reset_rollout()

    def _reset_rollout(self):
        self.n = 0
        self.sums = collections.Counter()
        self.terms = collections.Counter()

    def _on_training_start(self):
        self.ep_len = None

    def _on_rollout_start(self):
        self._reset_rollout()

    def _on_step(self) -> bool:
        actions = self.locals.get("clipped_actions", self.locals.get("actions"))
        infos, dones = self.locals.get("infos", ()), self.locals.get("dones", ())
        if self.ep_len is None: self.ep_len = np.zeros(len(infos), dtype=np.int64)
        actions = np.clip(np.asarray(actions, dtype=np.float64).reshape(len(infos), -1), -1.0, 1.0)
        for i, (info, done) in enumerate(zip(infos, dones)):
            u, steer, speed = actions[i, 1], actions[i, 0], float(info.get("speed", 0.0))
            self.n += 1
            self.sums["throttle"] += u > PEDAL_DEADBAND
            self.sums["brake"] += u < -PEDAL_DEADBAND
            self.sums["u_long"] += u
            self.sums["abs_steer"] += abs(steer)
            self.sums["speed"] += speed
            self.sums["idle"] += speed < IDLE_SPEED
            self.sums["off_track"] += bool(info.get("off_track", False))
            for name, value in info.get("reward_terms", {}).items():
                self.terms[name] += float(value)
            self.ep_len[i] += 1
            if done:
                timing = info.get("timing") or {}
                self.episodes.append({
                    "progress": float(info.get("cumulative_progress", 0.0)),
                    "cones": int(info.get("cone_hits", 0)),
                    "offtrack_s": float(timing.get("off_track_points", 0.0)) / 10.0,  # 10 points per s (game/env/timing.py:14)
                    "adjusted": float(timing.get("adjusted_time", 0.0)),
                    "seconds": float(self.ep_len[i]) * self.dt_agent,
                    "reason": info.get("termination_reason") or ("lap" if info.get("lap_completed") else ""),
                })
                self.ep_len[i] = 0
        return not self._stop

    def _policy_std(self):
        """Gaussian policy: mean exp(log_std). gSDE (use_sde): log_std is the std of the noise WEIGHTS, not of the
        action (SB3 StateDependentNoiseDistribution: noise = latent_sde @ W, W ~ N(0, std)), so use the actual per-state
        action std sqrt(sum_i latent_i^2 std_i^2) on the last rollout observations (pre-clip, action space)."""
        log_std = getattr(self.model.policy, "log_std", None)
        if log_std is None: return float("nan")
        if getattr(self.model.policy, "use_sde", False):
            stats = self._sde_action_stats()
            if stats is not None: return stats[0]
        return float(log_std.exp().mean().item())

    def _sde_action_stats(self):
        """(mean pre-clip action std, fraction of |mean action| > 1 i.e. saturated at the clip) or None."""
        try:
            import torch
            pol = self.model.policy
            obs = torch.as_tensor(np.asarray(self.model._last_obs), dtype=torch.float32, device=pol.device)
            with torch.no_grad():
                dist = pol.get_distribution(obs)
                std = dist.distribution.stddev.mean().item()
                limit = 2.65 if getattr(pol, "squash_output", False) else 1.0  # tanh(2.65)=0.99: squashed means saturate there
                sat = (dist.distribution.mean.abs() > limit).float().mean().item()
            return float(std), float(sat)
        except Exception:
            return None

    def _on_rollout_end(self) -> None:
        if self.n == 0: return
        row = {"timesteps": int(self.num_timesteps)}
        n = float(self.n)
        for key in ("throttle", "brake"):
            row[f"behavior/{key}_frac"] = self.sums[key] / n
        row["behavior/coast_frac"] = 1.0 - row["behavior/throttle_frac"] - row["behavior/brake_frac"]
        row["behavior/mean_u_long"] = self.sums["u_long"] / n
        row["behavior/mean_abs_steer"] = self.sums["abs_steer"] / n
        row["behavior/mean_speed"] = self.sums["speed"] / n
        row["behavior/idle_frac"] = self.sums["idle"] / n
        row["behavior/off_track_frac"] = self.sums["off_track"] / n
        for name, total in self.terms.items():
            row[f"reward/{name}"] = total / n
        row["policy/std"] = self._policy_std()
        if getattr(getattr(self.model, "policy", None), "use_sde", False):
            row["policy/std_sde_weights"] = float(self.model.policy.log_std.exp().mean().item())
            stats = self._sde_action_stats()
            if stats is not None: row["policy/action_sat_frac"] = stats[1]
        if self.episodes:
            eps = list(self.episodes)
            for key in ("progress", "cones", "offtrack_s", "adjusted", "seconds"):
                row[f"episode/{key}_mean"] = float(np.mean([e[key] for e in eps]))
            for reason in END_REASONS:
                row[f"episode/end_{reason}"] = float(np.mean([e["reason"] == reason for e in eps]))
            row["episode/n_window"] = len(eps)
            self.best_progress = max(self.best_progress, row["episode/progress_mean"])
        for key, value in row.items():
            if key != "timesteps": self.logger.record(key, value)
        row["alarms"] = self._check(row)
        with (self.run_dir / "behavior.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def _conditions(self, row):
        has_eps = "episode/progress_mean" in row
        fail = row.get("episode/end_barrier", 0.0) + row.get("episode/end_off_track", 0.0)
        return {
            "IDLE_COLLAPSE": row["behavior/idle_frac"] > 0.7,
            "BRAKE_DOMINANT": row["behavior/brake_frac"] > 0.7,
            "PROGRESS_REGRESSION": has_eps and self.best_progress >= 20.0
                                   and row["episode/progress_mean"] < 0.5 * self.best_progress,
            "EARLY_EXIT": has_eps and fail > 0.8 and row["episode/seconds_mean"] < 15.0,
            "STD_COLLAPSE": row["policy/std"] < 0.15 and row.get("episode/end_lap", 0.0) == 0.0,
            "ACTION_SATURATION": row.get("policy/action_sat_frac", 0.0) > 0.8 and row.get("episode/end_lap", 0.0) == 0.0,
        }

    def _check(self, row):
        fired = []
        for name, holds in self._conditions(row).items():
            self.streak[name] = self.streak[name] + 1 if holds else 0
            on = holds and self.streak[name] >= self.patience and self.num_timesteps >= self.min_steps
            self.logger.record(f"guard/alarm_{name}", float(on))
            if on and name not in self.active:
                fired.append(name)
                alert = {"timesteps": int(self.num_timesteps), "alarm": name,
                         "evidence": {k: v for k, v in row.items() if k != "alarms"}}
                with (self.run_dir / "alerts.jsonl").open("a") as fh:
                    fh.write(json.dumps(alert) + "\n")
                if name in self.stop_on: self._stop = True
            if on: self.active.add(name)
            else: self.active.discard(name)
        return sorted(self.active)
