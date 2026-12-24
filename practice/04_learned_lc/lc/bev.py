"""Point cloud -> BEV pseudo-image."""
from __future__ import annotations

import numpy as np


def make_bev(points: np.ndarray, rng: float = 40.0, res: float = 0.4) -> np.ndarray:
    """TODO(you): project points into a (C, H, W) float32 BEV.

    - keep |x|, |y| < rng; grid size = round(2 * rng / res) -> 200 x 200
    - channels: max height, point density, mean intensity (normalize each)
    - vectorize it: np.floor -> flat index -> np.maximum.at / np.bincount
    """
    raise NotImplementedError("make_bev")
