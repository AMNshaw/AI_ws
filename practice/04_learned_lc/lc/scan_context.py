"""Scan Context baseline (Kim & Kim, IROS 2018), vectorized numpy.

Descriptor: polar grid of num_ring x num_sector cells around the sensor, each cell
holds the max (lifted) point height. Matching = cosine distance between columns,
minimized over every circular column shift (= every yaw), after a ring-key
prefilter (ring key = per-ring mean, invariant to yaw).

Shift convention (checked against GT yaw on DCC01, scripts/eval.py prints it):
    shift s means query column c is compared with candidate column (c + s) % S,
    i.e. yaw(query -> candidate) ~ s * 360 / S. A same-direction revisit has
    s ~ 0, an opposite-direction revisit s ~ S / 2.

Differences from lio_slam_shaw scan_context_manager.cpp (on purpose):
  - all S shifts are searched exactly (one matmul) instead of a sector-key
    "fast align" followed by a +-search_ratio window;
  - no mirrored (rowwise().reverse()) candidate: that is an azimuth reflection,
    and a 180 deg revisit is already the shift s = S / 2.
"""
from __future__ import annotations

import numpy as np


def make_sc(points: np.ndarray, num_ring: int = 20, num_sector: int = 60,
            max_radius: float = 80.0, lidar_height: float = 2.0) -> np.ndarray:
    """(N, >=3) sensor-frame points -> (num_ring, num_sector) float32, empty cells 0.

    lidar_height lifts z so the ground (z ~ -1.93 on DCC01) is ~0 and every real
    cell is > 0; empty cells are exactly 0, which the distance treats as "no data".
    Same binning as the C++ (ceil, then clamp to [1, n]) but 0-based.
    """
    x, y = points[:, 0], points[:, 1]
    z = points[:, 2] + lidar_height
    r = np.hypot(x, y)
    keep = r <= max_radius
    x, y, z, r = x[keep], y[keep], z[keep], r[keep]

    ang = np.degrees(np.arctan2(y, x)) % 360.0                     # [0, 360)
    ring = np.clip(np.ceil(r / max_radius * num_ring).astype(np.int64), 1, num_ring) - 1
    sect = np.clip(np.ceil(ang / 360.0 * num_sector).astype(np.int64), 1, num_sector) - 1

    flat = ring * num_sector + sect
    desc = np.full(num_ring * num_sector, -np.inf, dtype=np.float32)
    np.maximum.at(desc, flat, z.astype(np.float32))
    occupied = np.bincount(flat, minlength=desc.size) > 0
    # An occupied cell whose max is <= 0 (below the assumed ground) would look
    # empty; clamp it to a tiny positive value so "empty" stays exactly 0.
    desc = np.where(occupied, np.maximum(desc, 1e-3), 0.0).astype(np.float32)
    return desc.reshape(num_ring, num_sector)


def ring_key(desc: np.ndarray) -> np.ndarray:
    """(..., R, S) -> (..., R): mean over sectors, yaw invariant."""
    return desc.mean(axis=-1)


def sector_key(desc: np.ndarray) -> np.ndarray:
    """(..., R, S) -> (..., S): mean over rings (used only by the C++ fast align)."""
    return desc.mean(axis=-2)


def _unit_columns(desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns scaled to unit L2 norm; empty columns stay 0. Returns (unit, nonempty)."""
    norm = np.linalg.norm(desc, axis=-2, keepdims=True)              # (..., 1, S)
    nonempty = norm[..., 0, :] > 1e-6                                # (..., S)
    unit = np.where(norm > 1e-6, desc / np.maximum(norm, 1e-6), 0.0)
    return unit.astype(np.float32), nonempty


def sc_distance_all_shifts(query: np.ndarray, cands: np.ndarray) -> np.ndarray:
    """(R, S) query vs (K, R, S) candidates -> (K, S) distance for every shift s.

    d(s) = 1 - mean over columns c that are non-empty in BOTH of
           cos(query[:, c], cand[:, (c + s) % S])

    Vectorized by rolling the QUERY instead of the candidates: stacking the S
    rolled copies gives a (S, R*S) matrix, and one matmul with the (K, R*S)
    candidates gives all K*S column-cosine sums at once.
    """
    R, S = query.shape
    qu, qm = _unit_columns(query)
    cu, cm = _unit_columns(cands)
    # rolled[s][:, c + s] = q[:, c]  ->  <rolled[s], cand> = sum_c q[:,c] . cand[:,c+s]
    rolled_q = np.stack([np.roll(qu, s, axis=1) for s in range(S)])           # (S, R, S)
    rolled_m = np.stack([np.roll(qm, s) for s in range(S)]).astype(np.float32)  # (S, S)
    sim = cu.reshape(len(cands), -1) @ rolled_q.reshape(S, -1).T               # (K, S)
    n_eff = cm.astype(np.float32) @ rolled_m.T                                 # (K, S)
    return np.where(n_eff > 0, 1.0 - sim / np.maximum(n_eff, 1), 1.0)


def sc_distance(query: np.ndarray, cands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SC distance from one query to K candidates, minimized over all S shifts.

    Args:   query (R, S), cands (K, R, S)
    Returns dist (K,) in [0, 2] (1.0 if no overlapping column), shift (K,) int
    """
    dist = sc_distance_all_shifts(query, cands)
    shift = dist.argmin(axis=1)
    return dist[np.arange(len(cands)), shift], shift


def retrieve(descs: np.ndarray, db_mask_fn, num_candidates: int = 10, top_n: int = 25,
             brute_force: bool = False):
    """Run SC place recognition for every frame as a query.

    Args:
        descs: (N, R, S) all descriptors of the sequence, time order
        db_mask_fn(i) -> (N,) bool: which frames query i may retrieve
        num_candidates: ring-key prefilter size (the C++ default is 10)
        top_n: length of the returned ranking (for Recall@1%). The first
               num_candidates entries are SC-reranked; the rest keep ring-key order.
        brute_force: skip the prefilter, SC-rank the whole database (diagnostic:
               separates "prefilter dropped the match" from "descriptor can't tell").

    Returns:
        ranked (N, top_n) int64 db indices, -1 padded / for empty databases
        score  (N,) SC distance of the top-1 (inf if no database)
        shift  (N,) column shift of the top-1
    """
    N = len(descs)
    keys = ring_key(descs)
    ranked = np.full((N, top_n), -1, dtype=np.int64)
    score = np.full(N, np.inf)
    shift = np.zeros(N, dtype=np.int64)
    for i in range(N):
        db = np.flatnonzero(db_mask_fn(i))
        if len(db) == 0:
            continue
        kd = np.linalg.norm(keys[db] - keys[i], axis=1)
        order = db[np.argsort(kd, kind="stable")]
        k = len(order) if brute_force else min(num_candidates, len(order))
        d, s = sc_distance(descs[i], descs[order[:k]])
        rerank = np.argsort(d, kind="stable")
        full = np.concatenate([order[:k][rerank], order[k:]])[:top_n]
        ranked[i, :len(full)] = full
        score[i], shift[i] = d[rerank[0]], s[rerank[0]]
    return ranked, score, shift
