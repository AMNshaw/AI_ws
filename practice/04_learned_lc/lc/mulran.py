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
    """Read MulRan global_pose.csv: T_world_base (vehicle base_link, NOT the lidar).
    Lidar pose = T_world_base @ base_to_lidar(cfg).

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


def make_transform(xyz, rpy_deg) -> np.ndarray:
    """4x4 homogeneous transform from translation and roll/pitch/yaw in degrees.

    Rotation = Rz(yaw) @ Ry(pitch) @ Rx(roll), the ROS / tf convention
    (scipy "xyz" lowercase = extrinsic axes, applied roll first).
    """
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def base_to_lidar(cfg) -> np.ndarray:
    """T_base_lidar from the config's extrinsic section."""
    return make_transform(cfg.extrinsic.base_lidar_xyz, cfg.extrinsic.base_lidar_rpy_deg)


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


OUSTER_POINTS = 64 * 1024  # OS1-64: 64 beams x 1024 columns, every file is exactly this


def load_scan(path: str | Path, min_range: float = 2.5) -> np.ndarray:
    """Read one MulRan Ouster .bin -> (N, 4) float32 [x, y, z, intensity], sensor frame.

    File = 65536 points x 4 float32, column-major (64 beams of column 0, then
    column 1, ...). Checked on DCC01: every file is 1048576 bytes.

    Dropped:
      - no-return points, stored as exactly (0, 0, 0): ~40% of each frame
      - points within min_range (horizontal) of the sensor: ego vehicle roof
    """
    pts = np.fromfile(path, dtype=np.float32)
    if pts.size != OUSTER_POINTS * 4:
        raise ValueError(f"{path}: {pts.size} floats, expected {OUSTER_POINTS * 4}")
    pts = pts.reshape(-1, 4)
    r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
    keep = np.any(pts[:, :3] != 0, axis=1) & (r2 >= min_range**2)
    return pts[keep]


def select_keyframes(positions: np.ndarray, min_dist: float) -> np.ndarray:
    """Keep a frame only after moving >= min_dist since the last KEPT frame.

    Measured from the last kept frame, not the previous frame: at 10 Hz and
    walking speed every step is < min_dist, so a step-based rule would drop
    everything; this one still keeps one frame per min_dist travelled.

    Args:
        positions: (M, 3) or (M, 2), in time order
    Returns:
        (K,) int64 indices into positions; always includes frame 0
    """
    if len(positions) == 0:
        return np.zeros(0, dtype=np.int64)
    keep = [0]
    last = positions[0]
    for i in range(1, len(positions)):
        if np.linalg.norm(positions[i] - last) >= min_dist:
            keep.append(i)
            last = positions[i]
    return np.array(keep, dtype=np.int64)
