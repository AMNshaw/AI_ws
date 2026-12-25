"""Point cloud -> BEV pseudo-image (same idea as PointPillars' pseudo-image)."""
from __future__ import annotations

import numpy as np

# Fixed normalization constants, chosen from DCC01 statistics (sensor frame):
#   z:         ground ~ -1.9 m, 95th pct 6.8 m
#   intensity: median 161, 99th pct 768, max ~6000 (retroreflectors)
#   points per 0.4 m cell: median 3, 99.9th pct 147, max ~1100 (next to the car)
# Fixed, NOT per-image min/max: per-image scaling would make the same building
# look different depending on what else is in the frame.
Z_MIN, Z_MAX = -2.5, 7.5
INTENSITY_MAX = 1000.0
DENSITY_CAP = 128


def make_bev(points: np.ndarray, rng: float = 40.0, res: float = 0.4) -> np.ndarray:
    """Project points into a (3, H, W) float32 BEV, all channels in [0, 1].

    Channels: 0 max height, 1 density, 2 mean intensity. Empty cells are 0.
    Layout: row = y, col = x, so bev[:, 0, 0] is (-rng, -rng); with
    imshow(origin="lower") +x points right and +y up, the car is in the center.
    """
    size = int(round(2 * rng / res))  # 200
    x, y, z, inten = points[:, 0], points[:, 1], points[:, 2], points[:, 3]

    ix = np.floor((x + rng) / res).astype(np.int64)
    iy = np.floor((y + rng) / res).astype(np.int64)
    inside = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    flat = iy[inside] * size + ix[inside]
    z, inten = z[inside], inten[inside]

    count = np.bincount(flat, minlength=size * size)
    occupied = count > 0

    zmax = np.full(size * size, -np.inf, dtype=np.float64)
    np.maximum.at(zmax, flat, z)
    height = np.zeros(size * size)
    height[occupied] = np.clip((zmax[occupied] - Z_MIN) / (Z_MAX - Z_MIN), 0, 1)

    density = np.minimum(np.log1p(count) / np.log1p(DENSITY_CAP), 1.0)

    isum = np.bincount(flat, weights=np.minimum(inten, INTENSITY_MAX), minlength=size * size)
    intensity = np.zeros(size * size)
    intensity[occupied] = isum[occupied] / count[occupied] / INTENSITY_MAX

    return np.stack([height, density, intensity]).reshape(3, size, size).astype(np.float32)
