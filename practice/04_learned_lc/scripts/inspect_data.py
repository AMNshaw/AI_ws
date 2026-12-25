"""Probe raw MulRan data before trusting any assumption about it.

    python scripts/inspect_data.py --seq DCC01 [--every 100]

Every probe answers ONE question and prints the evidence. Run this on each new
sequence (KAIST, Riverside) and compare with DCC01: if a number moves a lot,
the constants in lc/bev.py or lc/mulran.py may not fit that sequence.

Sampling: scans are read every --every frames (55 of 5542 for DCC01). Enough
for distributions; spread over the whole drive, not just the start.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lc.config import load_config, resolve
from lc.mulran import OUSTER_POINTS, list_scans, load_global_pose

PCT = [0.1, 1, 5, 50, 95, 99, 99.9]


def read_raw(path) -> np.ndarray:
    """Raw (65536, 4) float32, nothing filtered: probes must see the data as stored."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def is_no_return(p: np.ndarray) -> np.ndarray:
    return np.all(p[:, :3] == 0, axis=1)


def header(q: str):
    print(f"\n== {q}")


# ---------------------------------------------------------------- file format
def probe_file_sizes(paths):
    header("Q1  Do all scan files have the same size, and what layout does it imply?")
    sizes = np.array([p.stat().st_size for p in paths])
    uniq, counts = np.unique(sizes, return_counts=True)
    print(f"  distinct sizes: {dict(zip(uniq.tolist(), counts.tolist()))}")
    n_float = uniq[0] // 4
    for c in (3, 4, 5, 6, 8):
        if n_float % c == 0:
            n = n_float // c
            note = f" = 64 x {n // 64}" if n % 64 == 0 else ""
            print(f"  {c} fields/point -> {n} points{note}")


def probe_columns(sample):
    header("Q2  Which column is what? (range of each column, no-return points removed)")
    p = np.concatenate([q[~is_no_return(q)] for q in sample])
    for c in range(4):
        v = np.percentile(p[:, c], [1, 50, 99])
        print(f"  col {c}: p1 {v[0]:9.2f}  p50 {v[1]:9.2f}  p99 {v[2]:9.2f}  "
              f"integer-valued: {np.all(p[:, c] == np.round(p[:, c]))}")


def probe_finite(sample):
    header("Q3  Any NaN / inf?")
    bad = sum(int((~np.isfinite(q)).sum()) for q in sample)
    print(f"  non-finite values in {len(sample)} frames: {bad}")


# ---------------------------------------------------------------- what to drop
def probe_no_return(sample):
    header("Q4  How many no-return points, stored as exactly (0, 0, 0)?")
    n = np.array([is_no_return(q).sum() for q in sample])
    print(f"  per frame: min {n.min()}  mean {n.mean():.0f}  max {n.max()}  "
          f"({100 * n.mean() / OUSTER_POINTS:.0f}% of {OUSTER_POINTS})")
    # Near-zero but not exactly zero would mean a different encoding of "no return".
    p = np.concatenate([q[~is_no_return(q)] for q in sample])
    r3 = np.linalg.norm(p[:, :3], axis=1)
    print(f"  remaining points with 3D range < 0.5 m: {(r3 < 0.5).sum()}")


def probe_near_range(sample):
    header("Q5  Points very close to the sensor (ego vehicle)?")
    edges = [0, 1, 1.5, 2, 2.5, 3, 4, 5]
    h = np.zeros(len(edges) - 1)
    for q in sample:
        q = q[~is_no_return(q)]
        h += np.histogram(np.hypot(q[:, 0], q[:, 1]), bins=edges)[0]
    for a, b, v in zip(edges[:-1], edges[1:], h / len(sample)):
        print(f"  {a:3.1f}-{b:3.1f} m: {v:6.1f} pts/frame")


def probe_azimuth(sample):
    header("Q6  Is the full 360 deg covered? (share of points per 30 deg azimuth bin)")
    h = np.zeros(12)
    for q in sample:
        q = q[~is_no_return(q)]
        h += np.histogram(np.degrees(np.arctan2(q[:, 1], q[:, 0])), bins=12, range=(-180, 180))[0]
    share = 100 * h / h.sum()
    for lo, s in zip(range(-180, 180, 30), share):
        print(f"  [{lo:4d},{lo + 30:4d}) {s:5.1f}%  {'#' * int(s)}")
    print(f"  (uniform would be {100 / 12:.1f}% per bin)")


def probe_order(sample):
    header("Q7  Storage order: beam-major (1024 per beam) or column-major (64 per column)?")
    p = sample[len(sample) // 2]
    ok = ~is_no_return(p)
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    for block, name in [(64, "64-point blocks"), (1024, "1024-point blocks")]:
        stds = [np.std(az[i:i + block][ok[i:i + block]])
                for i in range(0, OUSTER_POINTS, block) if ok[i:i + block].sum() > block // 4]
        print(f"  azimuth std inside {name}: median {np.median(stds):6.1f} deg")
    print("  one full 360 deg sweep has std ~104 deg; a narrow wedge has a few deg")


# ---------------------------------------------------------------- value ranges for BEV
def probe_value_ranges(sample):
    header("Q8  Distributions that set BEV normalization (z, intensity, range)")
    p = np.concatenate([q[~is_no_return(q)] for q in sample])
    r = np.hypot(p[:, 0], p[:, 1])
    for name, v in [("z [m]", p[:, 2]), ("intensity", p[:, 3]), ("range [m]", r)]:
        print(f"  {name:10s} " + "  ".join(f"p{k}:{x:8.2f}" for k, x in zip(PCT, np.percentile(v, PCT))))
    print(f"  intensity max {p[:, 3].max():.0f};  points inside +/-40 m box: "
          f"{100 * np.mean((np.abs(p[:, 0]) < 40) & (np.abs(p[:, 1]) < 40)):.1f}%")


def probe_cell_counts(sample, rng=40.0, res=0.4):
    header("Q9  Points per BEV cell (sets density normalization)")
    size = int(round(2 * rng / res))
    counts = []
    for q in sample:
        q = q[~is_no_return(q)]
        ix = np.floor((q[:, 0] + rng) / res).astype(int)
        iy = np.floor((q[:, 1] + rng) / res).astype(int)
        m = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
        counts.append(np.bincount(iy[m] * size + ix[m], minlength=size * size))
    c = np.concatenate(counts)
    nz = c[c > 0]
    print(f"  occupied cells: {100 * (c > 0).mean():.1f}%")
    print("  count  " + "  ".join(f"p{k}:{x:6.0f}" for k, x in zip([50, 90, 99, 99.9], np.percentile(nz, [50, 90, 99, 99.9])))
          + f"  max:{nz.max()}")


# ---------------------------------------------------------------- poses
def probe_poses(pose_path, scan_ts):
    header("Q10 Is global_pose.csv parsed correctly?")
    ts, P = load_global_pose(pose_path)
    R, t = P[:, :3, :3], P[:, :3, 3]
    ortho = np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max()
    det = np.linalg.det(R)
    step = np.linalg.norm(np.diff(t, axis=0), axis=1)
    dt = np.diff(ts) * 1e-9
    print(f"  rows {len(ts)};  rate {1 / np.median(dt):.1f} Hz;  max gap {dt.max():.3f} s")
    big = np.flatnonzero(dt > 0.1)
    if len(big):
        # Interpolating across a gap assumes constant velocity inside it.
        worst = step[big] / np.maximum(dt[big], 1e-9)
        print(f"  gaps > 0.1 s: {len(big)};  largest jump across a gap {step[big].max():.2f} m "
              f"(speed {worst[np.argmax(step[big])]:.1f} m/s)")
    print(f"  rotation: max |R R^T - I| = {ortho:.1e};  det in [{det.min():.6f}, {det.max():.6f}]")
    print(f"  translation range x [{t[:, 0].min():.0f}, {t[:, 0].max():.0f}]  "
          f"y [{t[:, 1].min():.0f}, {t[:, 1].max():.0f}]  z [{t[:, 2].min():.1f}, {t[:, 2].max():.1f}]")
    print(f"  path length {step.sum():.0f} m;  max speed {np.max(step / dt):.1f} m/s")
    print(f"  float32 resolution at |y|={np.abs(t[:, 1]).max():.0f}: "
          f"{np.spacing(np.float32(np.abs(t[:, 1]).max())):.2f} m")
    out = (scan_ts < ts[0]) | (scan_ts > ts[-1])
    print(f"  scans outside pose time range: {out.sum()} "
          f"(before: {(scan_ts < ts[0]).sum()}, after: {(scan_ts > ts[-1]).sum()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--every", type=int, default=100, help="read every N-th scan")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seq_dir = resolve(cfg.data.root) / args.seq

    scan_ts, paths = list_scans(seq_dir / cfg.data.scan_dir)
    print(f"{args.seq}: {len(paths)} scans, sampling every {args.every}")
    probe_file_sizes(paths)
    sample = [read_raw(p) for p in paths[::args.every]]
    probe_columns(sample)
    probe_finite(sample)
    probe_no_return(sample)
    probe_near_range(sample)
    probe_azimuth(sample)
    probe_order(sample)
    probe_value_ranges(sample)
    probe_cell_counts(sample, cfg.bev.range, cfg.bev.resolution)
    probe_poses(seq_dir / cfg.data.pose_file, scan_ts)


if __name__ == "__main__":
    main()
