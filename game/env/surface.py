"""Surface grip field: tarmac, wet patch, kerb, grass and sand as a function of (s, e_y)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from game.env.track import ReferenceTrack


class SurfaceType(str, Enum):
    """Classification of racing circuit surface."""

    TARMAC = "tarmac"
    WET_PATCH = "wet_patch"
    KERB = "kerb"
    GRASS = "grass"
    SAND = "sand"


@dataclass(frozen=True)
class SurfaceProperties:
    """Instantaneous physical surface properties at a given spatial location.

    Attributes:
        mu: Peak normalized tire friction coefficient (dimensionless).
            E.g. 1.0 for dry tarmac, 0.28 for wet patch, 0.85 for kerb, 0.38-0.40 off-track.
        extra_drag: Additional rolling resistance coefficient / external drag factor.
            E.g. 0.0 on tarmac, 0.02 on kerb, 0.30 off-track on grass/sand.
        surface_type: Surface classification enum.
    """

    mu: float
    extra_drag: float
    surface_type: SurfaceType


class SurfaceField:
    """Friction and rolling resistance over the circuit, queried in Frenet coordinates (s, e_y)."""

    def __init__(self, track: ReferenceTrack) -> None:
        self.track = track
        self.wet_s_range = (430.0, 510.0)
        self.sand_s_range = (140.0, 235.0)

        self.tarmac_mu = 1.00
        self.wet_mu = 0.28
        self.kerb_mu = 0.85
        self.grass_mu = 0.40
        self.sand_mu = 0.38

        self.kerb_drag = 0.02
        self.offtrack_drag = 0.30
        self.kerb_width = 0.80

    def randomize(self, rng: np.random.RandomState) -> None:
        """Randomize tarmac grip and the wet patch position, length and friction."""
        self.tarmac_mu = float(rng.uniform(*(0.90, 1.05)))
        s_start = float(rng.uniform(*(80.0, 700.0)))
        w_len = float(rng.uniform(*(40.0, 70.0)))
        s_end = min(self.track.total_length - 40.0, s_start + w_len)
        self.wet_s_range = (s_start, s_end)
        self.wet_mu = float(rng.uniform(*(0.22, 0.35)))

    def query(self, s: float, e_y: float) -> SurfaceProperties:
        """Determine surface properties at arc length s and lateral offset e_y."""
        half_w = self.track.half_width
        dist_lat = abs(e_y)

        # 1. On Track: |e_y| <= w / 2
        if dist_lat <= half_w:
            if self.wet_s_range[0] <= s <= self.wet_s_range[1]:
                return SurfaceProperties(
                    mu=self.wet_mu,
                    extra_drag=0.0,
                    surface_type=SurfaceType.WET_PATCH,
                )
            return SurfaceProperties(
                mu=self.tarmac_mu,
                extra_drag=0.0,
                surface_type=SurfaceType.TARMAC,
            )

        # 2. Curb: w / 2 < |e_y| <= w / 2 + kerb_width
        if dist_lat <= half_w + self.kerb_width:
            return SurfaceProperties(
                mu=self.kerb_mu,
                extra_drag=self.kerb_drag,
                surface_type=SurfaceType.KERB,
            )

        # 3. Off-track: |e_y| > w / 2 + kerb_width
        # Outside of hairpin / heavy braking runoff is a deep sand trap (right side of track: e_y < -4.8)
        if (
            self.sand_s_range[0] <= s <= self.sand_s_range[1]
            and e_y < -(half_w + self.kerb_width)
        ):
            return SurfaceProperties(
                mu=self.sand_mu,
                extra_drag=self.offtrack_drag,
                surface_type=SurfaceType.SAND,
            )

        # General off-track is grass
        return SurfaceProperties(
            mu=self.grass_mu,
            extra_drag=self.offtrack_drag,
            surface_type=SurfaceType.GRASS,
        )
