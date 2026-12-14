"""Custom SB3 features extractors for the inputs & architecture experiments (inputs lead, 2026-10-21).

Selected in a run config with `features_extractor: <name>` (+ optional `features_extractor_kwargs`); train.py leaves
today's MlpPolicy/FlattenExtractor untouched when the key is absent. The extractor output feeds the usual pi/vf
MLP heads (net_arch). SB3 shares one extractor between actor and critic by default.

  lidar_cnn  Box vector containing 128 lidar ranges at [lidar_start, lidar_start+128) per frame (frames > 1 for stacked
             sets). Conv1d over the beams; the rest of the vector is passed through and concatenated. The lidar covers
             270 deg (game/sensors/lidar.py:21), so the beam axis is NOT a circle: padding defaults to "replicate";
             "circular" is available for comparison.
  bev_cnn    Dict {vec, bev}: small CNN on the (C,48,48) BEV, concatenated with the raw vec.
             size "small" (3 convs, 32-64-64) or "nature" (NatureCNN-style 8/4/3 kernels, 32-64-64).
  bev_ae     bev_cnn "small" whose conv encoder is initialised from a pretrained autoencoder
             (pretraining script and weights file are not part of rl2 yet; give a path relative to rl2/ or absolute), frozen or fine-tuned.
"""
from __future__ import annotations

import pathlib

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

_RL2 = pathlib.Path(__file__).resolve().parents[1]  # relative pretrained paths resolve against rl2/


class LidarCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, lidar_start: int = 9, frames: int = 1,
                 lidar_dim: int = 128, padding: str = "replicate", out_dim: int = 128):
        n = int(observation_space.shape[0])
        per = n // frames
        if per * frames != n or lidar_start + lidar_dim > per:
            raise ValueError(f"bad layout: n={n} frames={frames} lidar_start={lidar_start}")
        lid = torch.zeros(n, dtype=torch.bool)
        for f in range(frames):
            lid[f * per + lidar_start: f * per + lidar_start + lidar_dim] = True
        rest = int(n - lid.sum())
        super().__init__(observation_space, features_dim=out_dim + rest)
        self.frames, self.lidar_dim = frames, lidar_dim
        self.register_buffer("lid_idx", torch.nonzero(lid).ravel(), persistent=False)
        self.register_buffer("rest_idx", torch.nonzero(~lid).ravel(), persistent=False)
        self.conv = nn.Sequential(
            nn.Conv1d(frames, 16, 5, stride=2, padding=2, padding_mode=padding), nn.ReLU(),   # 64
            nn.Conv1d(16, 32, 5, stride=2, padding=2, padding_mode=padding), nn.ReLU(),       # 32
            nn.Conv1d(32, 32, 3, stride=2, padding=1, padding_mode=padding), nn.ReLU(),       # 16
            nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * (lidar_dim // 8), out_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lid = obs.index_select(1, self.lid_idx).view(-1, self.frames, self.lidar_dim)
        return torch.cat([self.head(self.conv(lid)), obs.index_select(1, self.rest_idx)], dim=1)


def bev_encoder(channels: int, size: str = "small") -> nn.Sequential:
    """Conv encoder for (C,48,48) -> flat vector. 'small': 32x24x24 -> 64x12x12 -> 64x6x6 (2304)."""
    if size == "small":
        return nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
    if size == "nature":  # NatureCNN kernels on 48x48: 8/4 -> 11, 4/2 -> 4, 3/1 -> 2 (64x2x2 = 256)
        return nn.Sequential(
            nn.Conv2d(channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(), nn.Flatten())
    raise ValueError(f"unknown bev encoder size {size!r}")


class BevCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, size: str = "small", out_dim: int = 256,
                 pretrained: str | None = None, freeze: bool = False):
        bev_space, vec_space = observation_space["bev"], observation_space["vec"]
        super().__init__(observation_space, features_dim=out_dim + int(vec_space.shape[0]))
        c = int(bev_space.shape[0])
        self.encoder = bev_encoder(c, size)
        with torch.no_grad():
            flat = int(self.encoder(torch.zeros(1, *bev_space.shape)).shape[1])
        self.head = nn.Sequential(nn.Linear(flat, out_dim), nn.ReLU())
        self.freeze = bool(freeze)
        self.pretrained = pretrained
        self.load_pretrained()
        if self.freeze:  # frozen = encoder and bottleneck fixed; only the pi/vf heads learn
            for p in list(self.encoder.parameters()) + list(self.head.parameters()):
                p.requires_grad_(False)

    def load_pretrained(self) -> None:
        """Copy the autoencoder weights in. SB3's ActorCriticPolicy re-initialises the features extractor
        orthogonally AFTER constructing it (stable_baselines3/common/policies.py:612-631), so train.py calls this
        again once the model exists; otherwise the pretrained weights would be silently overwritten."""
        if not self.pretrained:
            return
        path = pathlib.Path(self.pretrained)
        path = path if path.is_absolute() else _RL2 / path
        state = torch.load(path, map_location="cpu", weights_only=True)
        dev = next(self.encoder.parameters()).device
        self.encoder.load_state_dict(state["encoder"])
        if "head" in state and state["head"]["weight"].shape == self.head[0].weight.shape:
            self.head[0].load_state_dict(state["head"])  # the autoencoder's bottleneck layer
        self.to(dev)

    def forward(self, obs) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                z = self.head(self.encoder(obs["bev"]))
        else:
            z = self.head(self.encoder(obs["bev"]))
        return torch.cat([z, obs["vec"]], dim=1)


EXTRACTORS = {"lidar_cnn": LidarCNN, "bev_cnn": BevCNN, "bev_ae": BevCNN}
