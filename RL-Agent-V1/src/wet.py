"""Wet-ahead summary from BEV channel 6. Task 0.06."""
import numpy as np


def wet_ahead(bev: np.ndarray) -> np.ndarray:
    """Return float32[16]: mean wet mask per 5m band ahead of the car.

    Band k covers rows [75-5k, 80-5k) (k=0: rows 75-79, nearest), cols 40:56.
    """
    bev = np.asarray(bev)
    if bev.shape != (8, 96, 96):
        raise ValueError(f"bev shape must be (8, 96, 96), got {bev.shape}")
    ahead = bev[6, 0:80, 40:56]  # rows 0..79 ahead of car row 80
    if not np.isfinite(ahead).all():
        raise ValueError("bev channel 6 used region (rows 0:80, cols 40:56) must be finite")
    # Reverse so index 0 is nearest (row 79), then group 5 rows per band.
    bands = ahead[::-1].reshape(16, 5, 16)
    return bands.mean(axis=(1, 2), dtype=np.float64).astype(np.float32)
