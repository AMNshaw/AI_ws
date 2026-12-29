"""Probe 3: how much structure do two visits of the same place share, by BEV range?

    python scripts/probe_overlap.py --seqs KAIST02 DCC01 --n 80

For random revisit pairs (query, its GT-nearest earlier frame), scan B is moved
into scan A's sensor frame, both are gridded, and the IoU of "tall" cells
(highest point above --z-min, sensor frame) is measured. Two alignments:
  yaw    rotate B by the heading difference only; the lateral offset of the
         other lane stays. This is the best case for a rotation-invariant model.
  full   full relative pose: only occlusion, blind spot and sparsity are left.
"unrelated" pairs (> 100 m apart) give the chance level: overlap only helps
retrieval as far as it exceeds what two different places share anyway.
Raw scans are gridded directly, so no preprocessing is needed. At a given
resolution the near cells are identical for every range; what changes is only
how far out the comparison goes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lc.config import load_config, resolve
from lc.evaluate import gt_revisits, yaw_of
from lc.mulran import load_scan


def tall_cells(p: np.ndarray, rng: float, res: float, z_min: float) -> np.ndarray:
    n = int(round(2 * rng / res))
    p = p[p[:, 2] > z_min]
    ij = np.floor((p[:, :2] + rng) / res).astype(np.int64)
    ij = ij[((ij >= 0) & (ij < n)).all(axis=1)]
    g = np.zeros((n, n), dtype=bool)
    g[ij[:, 1], ij[:, 0]] = True
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seqs", nargs="+", default=["KAIST02", "DCC01"])
    ap.add_argument("--n", type=int, default=80, help="pairs per direction")
    ap.add_argument("--z-min", type=float, default=0.5)
    ap.add_argument("--grids", nargs="+", default=["40:0.4", "40:0.8", "80:0.4", "80:0.8"], help="range:resolution in m")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cache = resolve(cfg.data.cache)
    grids = [tuple(map(float, g.split(":"))) for g in args.grids]

    print("| seq | direction | pairs | grid | IoU yaw-aligned | IoU fully aligned | shared cells (yaw) |")
    print("|---|---|---|---|---|---|---|")
    for seq in args.seqs:
        idx = np.load(cache / seq / "index.npz")
        T, yaw = idx["poses"], yaw_of(idx["poses"])
        gt = gt_revisits(T[:, :2, 3], yaw, idx["timestamps"], 5.0, 30.0)
        for name, code in (("reverse", 2), ("same", 1), ("unrelated", 2)):
            rs = np.random.default_rng(0)
            q = rs.permutation(np.flatnonzero(gt["direction"] == code))[:args.n]
            acc = {g: [] for g in grids}
            for i in q:
                j = gt["nn"][i]
                if name == "unrelated":     # chance level: a frame of another place, heading-aligned
                    far = np.linalg.norm(T[:, :2, 3] - T[i, :2, 3], axis=1) > 100
                    j = rs.choice(np.flatnonzero(far))
                a = load_scan(idx["scan_files"][i])[:, :3].astype(np.float64)
                b = load_scan(idx["scan_files"][j])[:, :3].astype(np.float64)
                rel = np.linalg.inv(T[i]) @ T[j]                    # B sensor -> A sensor
                b_full = b @ rel[:3, :3].T + (0 if name == "unrelated" else rel[:3, 3])
                d = yaw[j] - yaw[i]
                c, s = np.cos(d), np.sin(d)
                b_yaw = np.c_[b[:, :2] @ np.array([[c, s], [-s, c]]), b[:, 2]]
                for g in grids:
                    ga, gy, gf = (tall_cells(p, *g, args.z_min) for p in (a, b_yaw, b_full))
                    acc[g].append(((ga & gy).sum() / max((ga | gy).sum(), 1),
                                   (ga & gf).sum() / max((ga | gf).sum(), 1), (ga & gy).sum()))
            for (r, res), v in acc.items():
                m = np.mean(v, axis=0)
                print(f"| {seq} | {name} | {len(q)} | ±{r:g} m, {res:g} m/cell | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.0f} |")


if __name__ == "__main__":
    main()
