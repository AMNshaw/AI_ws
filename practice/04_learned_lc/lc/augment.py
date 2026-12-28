"""BEV augmentation on the GPU."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def random_rotate(bev: torch.Tensor, max_deg: float = 180.0,
                  generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate every BEV about its center (the sensor) by its own random angle.

    A BEV is sensor-centered, so this is the image the same scan would give if
    the vehicle had a different heading at the same spot. Every positive pair
    then differs by a random rotation, not only the ~20% of anchors that have a
    reverse revisit in their batch.

    Args:
        bev: (B, C, H, W). Angles uniform in [-max_deg, max_deg).
    Returns:
        rotated (B, C, H, W) and the angles in degrees (B,).

    Nearest-neighbor sampling: empty cells stay exactly 0 and no fake heights
    are blended in from interpolating with empty neighbors. Pixels rotated in
    from outside the square (the corners) are 0, same as "no return".
    """
    B = bev.shape[0]
    deg = (torch.rand(B, device=bev.device, generator=generator) * 2 - 1) * max_deg
    rad = deg * (math.pi / 180.0)
    c, s = torch.cos(rad), torch.sin(rad)
    # affine_grid maps output pixel coords -> input coords (normalized [-1, 1]).
    theta = torch.zeros(B, 2, 3, device=bev.device, dtype=bev.dtype)
    theta[:, 0, 0], theta[:, 0, 1] = c, -s
    theta[:, 1, 0], theta[:, 1, 1] = s, c
    grid = F.affine_grid(theta, list(bev.shape), align_corners=False)
    out = F.grid_sample(bev, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return out, deg
