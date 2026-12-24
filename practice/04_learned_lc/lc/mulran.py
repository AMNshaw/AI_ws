"""MulRan I/O: GT poses, scan listing, pose interpolation.

Timestamps are kept as int64 nanoseconds everywhere. A MulRan timestamp is
~1.5e18 ns, beyond float64's exact-integer range (2^53 ~ 9e15), so never parse
it as float. Only differences relative to a reference time go to float.

Ported from lio_slam_shaw interpolateNavState (imu_deskew_preprocessor.cpp),
with one deliberate change: queries outside the pose time range are marked
invalid instead of clamped to the first/last pose. Clamping is harmless for
deskew (ms offsets) but here it would give wrong positions -> wrong labels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def load_global_pose(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read MulRan global_pose.csv.

    Expected row: timestamp_ns, r11, r12, r13, tx, r21, r22, r23, ty, r31, r32, r33, tz
    (3x4 [R|t], row-major). Verified on DCC01: R orthonormal, ~4.9 km path.
    Translations are UTM (x ~ 3.5e5, y ~ 4.0e6 m): keep float64, float32 only
    resolves ~0.25 m at that magnitude.

    Returns:
        ts:    (N,) int64 ns, sorted ascending
        poses: (N, 4, 4) float64 homogeneous transforms
    """
    ts = np.loadtxt(csv_path, delimiter=",", usecols=0, dtype=np.int64, ndmin=1)
    vals = np.loadtxt(csv_path, delimiter=",", usecols=range(1, 13), dtype=np.float64, ndmin=2)
    poses = np.tile(np.eye(4), (len(ts), 1, 1))
    poses[:, :3, :] = vals.reshape(-1, 3, 4)
    order = np.argsort(ts, kind="stable")
    return ts[order], poses[order]


def list_scans(scan_dir: str | Path, suffix: str = ".bin") -> tuple[np.ndarray, list[Path]]:
    """Scans named <timestamp_ns>.bin -> (sorted int64 timestamps, matching paths)."""
    paths = [p for p in Path(scan_dir).iterdir() if p.suffix == suffix]
    paths.sort(key=lambda p: int(p.stem))
    ts = np.array([int(p.stem) for p in paths], dtype=np.int64)
    return ts, paths


def interpolate_poses(
    pose_ts: np.ndarray, poses: np.ndarray, query_ts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate poses at query times: translation lerp, rotation slerp.

    Args:
        pose_ts:  (N,) int64 ns, sorted ascending, N >= 2
        poses:    (N, 4, 4)
        query_ts: (M,) int64 ns, any order

    Returns:
        out:   (M, 4, 4) interpolated poses (identity where invalid)
        valid: (M,) bool, False where query is outside [pose_ts[0], pose_ts[-1]]
    """
    pose_ts = np.asarray(pose_ts, dtype=np.int64)
    query_ts = np.asarray(query_ts, dtype=np.int64)
    if len(pose_ts) < 2:
        raise ValueError("need at least 2 poses to interpolate")
    if np.any(np.diff(pose_ts) <= 0):
        raise ValueError("pose timestamps must be strictly increasing")

    valid = (query_ts >= pose_ts[0]) & (query_ts <= pose_ts[-1])
    out = np.tile(np.eye(4), (len(query_ts), 1, 1))
    if not valid.any():
        return out, valid

    t0 = pose_ts[0]
    pt = (pose_ts - t0).astype(np.float64) * 1e-9   # relative seconds: safe in float64
    qt = (query_ts[valid] - t0).astype(np.float64) * 1e-9

    # Translation: same bracketing as std::lower_bound in the C++ version.
    i1 = np.clip(np.searchsorted(pt, qt, side="left"), 1, len(pt) - 1)
    i0 = i1 - 1
    alpha = ((qt - pt[i0]) / (pt[i1] - pt[i0]))[:, None]
    trans = poses[:, :3, 3]
    out[valid, :3, 3] = trans[i0] + alpha * (trans[i1] - trans[i0])

    # Rotation: scipy Slerp does the bracketing itself.
    slerp = Slerp(pt, Rotation.from_matrix(poses[:, :3, :3]))
    out[valid, :3, :3] = slerp(qt).as_matrix()
    return out, valid


def load_scan(path: str | Path) -> np.ndarray:
    """TODO(you): read one Ouster .bin.

    Read the first frame by hand first: np.fromfile(..., np.float32), check the
    total length, try reshapes, look at value ranges per column. Don't assume.
    Return (N, C) float32 with x, y, z, intensity in the first 4 columns.
    """
    raise NotImplementedError("load_scan: implement after inspecting a real frame")


def select_keyframes(positions: np.ndarray, min_dist: float) -> np.ndarray:
    """TODO(you, optional): keep a frame only after moving >= min_dist since the last kept one.

    Args:
        positions: (M, 3) or (M, 2), in time order
    Returns:
        (K,) int indices into positions
    """
    raise NotImplementedError("select_keyframes: implement the distance-based filter")
