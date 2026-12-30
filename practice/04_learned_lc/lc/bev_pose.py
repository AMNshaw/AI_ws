"""Relative pose of two BEVPlace++ images: FAST corners -> feature matching -> RANSAC.

Same steps as the authors' kitti_dataset.evaluateResults and RANSAC.py (BEVPlace2, MIT):
the local feature of a corner is the network's feature map read at that pixel, each
corner is matched to its nearest neighbour in feature space, and a rotation plus
translation is voted for by the matches. The network needs no training for this step.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lc.bevplace import CELL, SIZE


def corners(img: np.ndarray) -> np.ndarray:
    """(201, 201) uint8 -> (K, 2) pixel (col, row) of FAST corners."""
    kp = cv2.FastFeatureDetector_create().detect(img, None)
    return np.array([k.pt for k in kp], np.float32).reshape(-1, 2)


def to_metres(px: np.ndarray) -> np.ndarray:
    """Pixel (col, row) -> lidar frame (x, y) of the cell centre; inverse of bevplace_image."""
    half = SIZE // 2
    return np.stack([half - px[:, 1], half - px[:, 0]], 1) * CELL + CELL / 2


def sample(fmap: torch.Tensor, px: np.ndarray) -> torch.Tensor:
    """(128, h, w) feature map, (K, 2) pixels -> (K, 128) unit features. Reading the small
    map at the corners equals upsampling all of it to 201 x 201 first, but is much cheaper."""
    g = torch.from_numpy(px).to(fmap.device) / (SIZE - 1) * 2 - 1
    f = F.grid_sample(fmap[None].float(), g[None, None], mode="bicubic", align_corners=True)
    return F.normalize(f[0, :, 0].T, dim=1)


def fit(a: np.ndarray, b: np.ndarray):
    """Least-squares yaw, t with b = R(yaw) a + t. a, b: (..., n, 2)."""
    ma, mb = a.mean(-2, keepdims=True), b.mean(-2, keepdims=True)
    p, q = a - ma, b - mb
    yaw = np.arctan2((p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(-1), (p * q).sum((-1, -2)))
    return yaw, (mb - turn(ma, yaw[..., None]))[..., 0, :]


def turn(a: np.ndarray, yaw) -> np.ndarray:
    """Rotate points (..., 2) by yaw, which broadcasts against a[..., 0]."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * a[..., 0] - s * a[..., 1], s * a[..., 0] + c * a[..., 1]], -1)


def ransac(a: np.ndarray, b: np.ndarray, rng, iters: int = 1000, tol: float = 0.5):
    """Matches a[i] <-> b[i] in metres, many of them wrong -> (yaw, t, number that agree)."""
    if len(a) < 2:
        return 0.0, np.zeros(2), 0
    i = rng.integers(0, len(a), iters)
    j = (i + rng.integers(1, len(a), iters)) % len(a)                    # always another match
    pair = np.stack([i, j], 1)
    yaw, t = fit(a[pair], b[pair])                                       # one guess per pair of matches
    ok = np.linalg.norm(turn(a[None], yaw[:, None]) + t[:, None] - b, axis=-1) < tol
    best = ok[ok.sum(1).argmax()]
    if not best.any():                                                   # no guess fits even its own pair
        return 0.0, np.zeros(2), 0
    yaw, t = fit(a[best], b[best])                                       # refine on all that agree
    return float(yaw), t, int(best.sum())


def relative_pose(px_q, f_q, px_c, f_c, rng):
    """Pose of the query scan in the candidate's lidar frame: (yaw, (x, y), votes)."""
    if len(px_q) < 2 or len(px_c) < 2:
        return 0.0, np.zeros(2), 0
    nn = (f_q @ f_c.T).argmax(1).cpu().numpy()
    return ransac(to_metres(px_q), to_metres(px_c)[nn], rng)
