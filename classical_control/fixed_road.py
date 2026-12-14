"""The fixed road (cones and grip) of the saved classical-control lap, kept outside the playable game."""

from pathlib import Path

import numpy as np

from game.env.obstacles import Obstacle
from game.env.racecar_env import RacecarGymEnv
from game.env.track import ReferenceTrack

SEED = 20261012
DT = 0.02
ACTIONS_PATH = Path(__file__).with_name("saved_lap_actions.npy")


def fixed_cones(track: ReferenceTrack) -> list[Obstacle]:
    placements = (
        ("chicane", ((290.0, -1.5), (305.0, 1.2), (320.0, -1.2), (335.0, 1.0))),
        ("hairpin", ((190.0, 1.5), (203.0, 2.0), (216.0, 1.0))),
        ("slalom", ((470.0, -1.5), (490.0, 1.5), (510.0, -1.5), (530.0, 1.5))),
    )
    cones: list[Obstacle] = []
    for section, positions in placements:
        for index, (s, lateral_offset) in enumerate(positions):
            x, y, _ = track.to_cartesian(s, lateral_offset)
            cones.append(Obstacle(
                pos=(x, y), radius=0.25,
                category="cone", obstacle_id=f"cone_{section}_{index}",
            ))
    return cones


class FrozenRoadEnv(RacecarGymEnv):
    """Use the fixed cones and grip of the recorded classical-control lap."""

    def _configure_world(self, rng: np.random.RandomState) -> None:
        self.surface_field.tarmac_mu = 1.0
        self.surface_field.wet_s_range = (430.0, 510.0)
        self.surface_field.wet_mu = 0.28
        self.bev_sensor.update_surface_field(self.surface_field)
        self.obstacle_manager.obstacles = fixed_cones(self.track)
        self.scenario_name = "track_cones"
