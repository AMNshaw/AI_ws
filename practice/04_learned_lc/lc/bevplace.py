"""BEVPlace++ global descriptor (REIN), rewritten for training here and for export to C++.

Architecture and weights: Luo et al., "BEVPlace++: Fast, Robust, and Lightweight LiDAR
Global Localization for Unmanned Ground Vehicles", github.com/zjuluolun/BEVPlace2, MIT
License, Copyright (c) the BEVPlace2 authors. Same parameter names as REIN.py, so
their checkpoint loads directly; tests/test_bevplace.py pins the output.

The local features behind their RANSAC pose come from the same feature map; see
lc/bev_pose.py. Changed: NetVLAD in closed form instead of a loop over clusters.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

RANGE, CELL = 40.0, 0.4
SIZE = 2 * int(np.floor(RANGE / CELL + 1e-9)) + 1          # 201


def voxel_centroids(p: np.ndarray, leaf: float) -> np.ndarray:
    """(N, 3) -> one mean point per occupied voxel, grid fixed at the origin as in pcl::VoxelGrid."""
    vox = np.floor(p / leaf).astype(np.int64)
    _, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    return np.stack([np.bincount(inv, p[:, k]) / cnt for k in range(3)], 1)


def bevplace_image(points: np.ndarray, r: float = RANGE, g: float = CELL) -> np.ndarray:
    """(N, >=3) points -> (201, 201) uint8 density image, as the authors' gen_bev_images.py.

    The cloud is first reduced to one centroid per 0.4 m voxel, so a pixel counts the
    occupied voxels above that cell (roughly: how tall the structure is), not raw points.
    Counts are capped at 10 and scaled so that the fullest pixel of the image is 255.
    """
    p = points[(np.abs(points[:, :3]) < r).all(1), :3].astype(np.float64)
    if not len(p):
        return np.zeros((SIZE, SIZE), np.uint8)
    vox = np.floor((p - (p.min(0) - g / 2)) / g).astype(np.int64)      # Open3D's voxel origin
    key = (vox[:, 0] * 4096 + vox[:, 1]) * 4096 + vox[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    c = np.stack([np.bincount(inv, p[:, k]) / cnt for k in range(2)], 1)
    half = SIZE // 2
    col = half - np.floor(c[:, 1] / g).astype(np.int64)
    row = half - np.floor(c[:, 0] / g).astype(np.int64)
    ok = (col >= 0) & (col < SIZE) & (row >= 0) & (row < SIZE)
    img = np.minimum(np.bincount(row[ok] * SIZE + col[ok], minlength=SIZE * SIZE), 10).reshape(SIZE, SIZE)
    return np.rint(img / img.max() * 255).astype(np.uint8)


class REM(nn.Module):
    """Runs the CNN on the image turned to 8 headings, turns the 8 feature maps back and
    keeps the maximum: a heading change of the vehicle only rotates the result."""

    def __init__(self, rotations: int = 8):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        self.encoder = nn.Sequential(*list(r.children())[:-4])           # up to layer2: 128 ch, 1/8
        a = -2 * math.pi * torch.arange(rotations) / rotations
        c, s, z = a.cos(), a.sin(), torch.zeros_like(a)
        self.register_buffer("turn", torch.stack([c, -s, z, s, c, z], 1).view(-1, 2, 3), persistent=False)
        self.register_buffer("back", torch.stack([c, s, z, -s, c, z], 1).view(-1, 2, 3), persistent=False)

    @staticmethod
    def warp(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        grid = F.affine_grid(theta.expand(x.shape[0], 2, 3), list(x.shape), align_corners=True)
        return F.grid_sample(x, grid.to(x.dtype), mode="bicubic", align_corners=True)

    def features(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return self.warp(self.encoder(self.warp(x, self.turn[k])), self.back[k])

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:              # (B, 3, H, W) -> (B, 128, H/8, W/8)
        out = self.features(x, 0)
        for k in range(1, self.turn.shape[0]):
            out = torch.maximum(out, self.features(x, k))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:                  # (B, 3, H, W) -> (B, 128, H/4, W/4)
        out = self.feature_map(x)
        # Upsample with grid_sample, not F.interpolate: beyond the border it reads 0, as in
        # the authors' code; F.interpolate repeats the edge, which shifts the descriptor by 0.01.
        eye = torch.eye(2, 3, device=x.device)[None].expand(x.shape[0], 2, 3)
        grid = F.affine_grid(eye, [x.shape[0], 1, x.shape[2] // 4, x.shape[3] // 4], align_corners=True)
        out = F.grid_sample(out.float(), grid, mode="bicubic", align_corners=True)
        return F.normalize(out, dim=1)


class NetVLAD(nn.Module):
    """64 learned "words"; the descriptor holds, per word, how the local features assigned
    to it differ from it on average. No positions are kept: the feature map may rotate."""

    def __init__(self, num_clusters: int = 64, dim: int = 128):
        super().__init__()
        self.conv = nn.Conv2d(dim, num_clusters, kernel_size=1, bias=False)
        self.centroids = nn.Parameter(torch.rand(num_clusters, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:                  # (B, C, H, W) -> (B, K*C)
        a = self.conv(x).flatten(2).softmax(1)                           # (B, K, HW)
        v = a @ x.flatten(2).transpose(1, 2) - a.sum(2, keepdim=True) * self.centroids
        return F.normalize(F.normalize(v, dim=2).flatten(1), dim=1)


class BEVPlace(nn.Module):
    dim = 128 * 64

    def __init__(self, weights: str | Path | None = None):
        super().__init__()
        self.rem, self.pooling = REM(), NetVLAD()
        if weights:
            self.load_state_dict(load_kitti_weights(weights))

    def forward(self, img: torch.Tensor) -> torch.Tensor:                # (B, 1, 201, 201), 0..255 -> (B, 8192)
        if img.shape[1] != 1:
            raise ValueError("BEVPlace needs 1-channel density images: make them with scripts/preprocess_bevplace.py")
        f = self.rem(img.float().expand(-1, 3, -1, -1) / 256)
        with torch.autocast("cuda", enabled=False):             # softmax and norms in fp32
            return self.pooling(f.float())

    def param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]:
        return [{"params": self.rem.parameters(), "lr": lr_backbone},
                {"params": self.pooling.parameters(), "lr": lr_head}]


def load_kitti_weights(path: str | Path) -> dict:
    """The authors' model_best.pth.tar -> state dict, without running code from the file.

    It also holds one numpy number (its best score, unused here) under numpy 1's name,
    which numpy 2 renamed; a stand-in keeps torch.load in weights_only mode."""
    import _codecs

    def scalar(*_):
        return None
    scalar.__module__, scalar.__qualname__ = "numpy.core.multiarray", "scalar"
    safe = [scalar, np.dtype, type(np.dtype("f8")), type(np.dtype("f4")), _codecs.encode]
    with torch.serialization.safe_globals(safe):
        sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    return {k.removeprefix("module."): v for k, v in sd.items()}


def build_model(cfg_model) -> nn.Module:
    """cfg.model -> network. `arch: bevplace` or the project's own PlaceNet (default)."""
    from lc.config import resolve
    from lc.model import PlaceNet
    get = cfg_model.get if isinstance(cfg_model, dict) else lambda k, d=None: getattr(cfg_model, k, d)
    if get("arch", "placenet") == "bevplace":
        w = get("weights")
        return BEVPlace(resolve(w) if w else None)
    return PlaceNet(dim=get("dim"), pretrained=get("pretrained"), gem_p=get("gem_p"))


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    """A runs/<exp>/*.pt of either architecture -> (model on the GPU, the whole checkpoint)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(dict(ckpt["config"]["model"], pretrained=False, weights=None))
    model.load_state_dict(ckpt["model"])
    return model.cuda(), ckpt
