"""PPO that collects rollouts on the CPU and runs the gradient updates on another device (inputs lead, 2026-10-21).

Why: on this Apple M4, a BEV CNN update on the CPU costs ~1.5 s per 512-sample minibatch under load (~2 min per PPO
update), while on MPS it is ~50 ms; but MPS inference at batch 4 has ~15 ms latency per call, which would dominate
rollouts. So: act on the CPU (batch n_envs), learn on MPS. Selected with config key `update_device: mps` in train.py.
The saved model is a plain PPO zip with CPU tensors; evaluate.py loads it with PPO.load unchanged.
"""
from __future__ import annotations

import torch
from stable_baselines3 import PPO


def _move_optimizer(opt: torch.optim.Optimizer, device: torch.device) -> None:
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


class SplitDevicePPO(PPO):
    def __init__(self, *args, update_device: str = "mps", **kwargs):
        kwargs["device"] = "cpu"
        super().__init__(*args, **kwargs)
        self.update_device = torch.device(update_device)

    def _place(self, device: torch.device) -> None:
        self.policy.to(device)
        _move_optimizer(self.policy.optimizer, device)
        self.device = device
        self.rollout_buffer.device = device

    def train(self) -> None:
        self._place(self.update_device)
        try:
            super().train()
        finally:
            self._place(torch.device("cpu"))

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["update_device"]
