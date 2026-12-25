"""Positive / negative labels from GT positions.

Frames from several sequences of the same place are pooled into one global
index, so positives include cross-session matches (KAIST01 frame <-> KAIST02
frame), not only temporally adjacent frames of the same drive. This works
because MulRan GT poses of one place share a frame (UTM).

Neighbor lists are stored in CSR form instead of a pickled object array:
    neighbors of frame i = idx[ptr[i]:ptr[i + 1]]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def to_csr(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(l) for l in lists])
    idx = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
    return ptr, idx


def csr_row(ptr: np.ndarray, idx: np.ndarray, i: int) -> np.ndarray:
    return idx[ptr[i]:ptr[i + 1]]


def build_labels(xy: np.ndarray, pos_dist: float, neg_dist: float) -> dict:
    """Neighbor lists by 2D GT distance.

    positives[i]:     frames within pos_dist of i, excluding i itself
    non_negatives[i]: frames within neg_dist of i, including i. A negative is
                      any frame NOT in this list (> neg_dist away). Frames in
                      (pos_dist, neg_dist] are neither: ambiguous, never used.
    Storing non-negatives (small) instead of negatives (almost everything) keeps
    the file small; sampling a negative = sample uniformly, reject if listed.
    """
    tree = cKDTree(xy)
    pos = tree.query_ball_point(xy, r=pos_dist, return_sorted=True)
    nonneg = tree.query_ball_point(xy, r=neg_dist, return_sorted=True)
    pos = [np.array([j for j in row if j != i], dtype=np.int64) for i, row in enumerate(pos)]
    nonneg = [np.asarray(row, dtype=np.int64) for row in nonneg]
    pos_ptr, pos_idx = to_csr(pos)
    nn_ptr, nn_idx = to_csr(nonneg)
    return {"pos_ptr": pos_ptr, "pos_idx": pos_idx, "nonneg_ptr": nn_ptr, "nonneg_idx": nn_idx}


def build_pool_labels(cache: Path, seqs: list[str], pos_dist: float, neg_dist: float) -> dict:
    """Pool the cached keyframes of `seqs` and label them jointly."""
    seq_id, frame, ts, xy = [], [], [], []
    for k, s in enumerate(seqs):
        index = np.load(cache / s / "index.npz")
        n = len(index["timestamps"])
        seq_id.append(np.full(n, k, dtype=np.int64))
        frame.append(np.arange(n, dtype=np.int64))
        ts.append(index["timestamps"])
        xy.append(index["poses"][:, :2, 3])
    out = {
        "seqs": np.array(seqs),
        "seq_id": np.concatenate(seq_id),     # global i -> which sequence
        "frame": np.concatenate(frame),       # global i -> keyframe index within that sequence
        "timestamps": np.concatenate(ts),
        "xy": np.concatenate(xy),             # float64 UTM: do not cast to float32
    }
    out.update(build_labels(out["xy"], pos_dist, neg_dist))
    return out
