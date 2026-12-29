"""Training label files for the place-diversity experiment (exp 6).

    python scripts/build_subset_labels.py --config configs/exp4_cosine.yaml

Writes, for every train place, three subsets of the full pool:
  area50 / area25  a contiguous region holding 50 % / 25 % of the frames
  thin25           the whole area kept, a random 25 % of its 8 m cells
area25 and thin25 have about the same number of frames; what differs is how much
ground (how many different places) they are spread over. A region is a half-plane cut along one direction. The direction is
the one where frames AND frames with a reverse positive are both closest to the
target share, so a region does not lose all (or keep all) reverse examples.
area25 lies inside area50. Neighbor lists are rebuilt inside the subset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.spatial import cKDTree

from build_labels import label_suffix, place_of, summarize
from lc.config import load_config, resolve
from lc.evaluate import yaw_of
from lc.labels import build_labels, build_pool_labels


def has_reverse(xy, yaw, r):
    out = np.zeros(len(xy), dtype=bool)
    for i, n in enumerate(cKDTree(xy).query_ball_point(xy, r)):
        d = np.abs((np.degrees(yaw[n] - yaw[i]) + 180) % 360 - 180)
        out[i] = (d > 135).any()
    return out


def cut_direction(xy, rev):
    """Angle whose half-plane cuts at 25 % and 50 % of the frames keep the reverse share closest to target."""
    best = (np.inf, 0.0)
    for deg in range(0, 360, 5):
        a = np.radians(deg)
        s = xy @ np.array([np.cos(a), np.sin(a)])
        err = sum(abs(rev[s <= np.quantile(s, f)].sum() / max(rev.sum(), 1) - f) for f in (0.25, 0.5))
        best = min(best, (err, a))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp4_cosine.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cache = resolve(cfg.data.cache)
    places = {}
    for s in cfg.splits.train:
        places.setdefault(place_of(s), []).append(s)

    for place, seqs in places.items():
        lab = build_pool_labels(cache, seqs, cfg.labels.pos_dist, cfg.labels.neg_dist)
        xy = lab["xy"]
        yaw = np.concatenate([yaw_of(np.load(cache / s / "index.npz")["poses"]) for s in seqs])
        rev = has_reverse(xy, yaw, cfg.labels.pos_dist)
        # no reverse frames (Riverside): cut along the longest axis of the drive
        c = xy - xy.mean(0)
        axis = np.linalg.eigh(c.T @ c)[1][:, -1]
        a = cut_direction(c, rev) if rev.any() else np.arctan2(axis[1], axis[0])
        s = c @ np.array([np.cos(a), np.sin(a)])
        keep = {"area50": s <= np.quantile(s, 0.5), "area25": s <= np.quantile(s, 0.25)}
        # Thin by 8 m cells, not by single frames: dropping frames one by one leaves
        # most Riverside anchors without the K-1 positives the sampler needs.
        cell = np.unique(np.floor(xy / 8), axis=0, return_inverse=True)[1].ravel()
        order = np.random.default_rng(0).permutation(cell.max() + 1)
        total = np.cumsum(np.bincount(cell)[order])
        keep["thin25"] = np.isin(cell, order[:np.searchsorted(total, keep["area25"].sum()) + 1])
        for name, k in keep.items():
            sub = {n: (v if n == "seqs" else v[k]) for n, v in lab.items() if not n.endswith(("_ptr", "_idx"))}
            sub.update(build_labels(sub["xy"], cfg.labels.pos_dist, cfg.labels.neg_dist))
            out = f"train_{place}{label_suffix(cfg)}_{name}"
            np.savez(cache / "labels" / f"{out}.npz", **sub)
            summarize(out, sub)
            tiles = len(np.unique(np.floor(xy[k] / 25), axis=0))
            rtiles = len(np.unique(np.floor(xy[k & rev] / 25), axis=0)) if rev.any() else 0
            print(f"    25 m tiles {tiles}, frames with a reverse positive (full pool) {int((k & rev).sum())} in {rtiles} tiles")


if __name__ == "__main__":
    main()
