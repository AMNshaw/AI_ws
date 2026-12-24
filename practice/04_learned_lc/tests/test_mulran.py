"""Tests for lc.mulran pose loading and interpolation.  Run: pytest tests/"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lc.config import load_config
from lc.mulran import interpolate_poses, list_scans, load_global_pose

T0 = 1_566_535_940_000_000_000  # realistic MulRan-scale ns timestamp (> 2^53)


def make_pose(yaw_deg, xyz):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def test_midpoint_lerp_and_slerp():
    ts = np.array([T0, T0 + 100_000_000], dtype=np.int64)
    poses = np.stack([make_pose(0, [0, 0, 0]), make_pose(90, [10, 20, 2])])
    out, valid = interpolate_poses(ts, poses, np.array([T0 + 50_000_000]))
    assert valid.all()
    np.testing.assert_allclose(out[0, :3, 3], [5, 10, 1], atol=1e-9)
    yaw = Rotation.from_matrix(out[0, :3, :3]).as_euler("zyx", degrees=True)[0]
    assert yaw == pytest.approx(45.0, abs=1e-6)


def test_slerp_takes_short_way_across_180():
    ts = np.array([T0, T0 + 1_000_000_000], dtype=np.int64)
    poses = np.stack([make_pose(170, [0, 0, 0]), make_pose(-170, [0, 0, 0])])
    out, _ = interpolate_poses(ts, poses, np.array([T0 + 500_000_000]))
    yaw = Rotation.from_matrix(out[0, :3, :3]).as_euler("zyx", degrees=True)[0]
    assert abs(abs(yaw) - 180.0) < 1e-6  # not 0


def test_exact_hits_return_input_poses():
    ts = T0 + np.array([0, 100, 250, 400], dtype=np.int64) * 1_000_000
    poses = np.stack([make_pose(10 * i, [i, -i, 0.5 * i]) for i in range(4)])
    out, valid = interpolate_poses(ts, poses, ts)
    assert valid.all()
    np.testing.assert_allclose(out, poses, atol=1e-9)


def test_out_of_range_is_invalid_not_clamped():
    ts = np.array([T0, T0 + 100_000_000], dtype=np.int64)
    poses = np.stack([make_pose(0, [0, 0, 0]), make_pose(0, [1, 0, 0])])
    q = np.array([T0 - 1, T0, T0 + 100_000_000, T0 + 100_000_001], dtype=np.int64)
    out, valid = interpolate_poses(ts, poses, q)
    assert valid.tolist() == [False, True, True, False]
    np.testing.assert_allclose(out[~valid], np.tile(np.eye(4), (2, 1, 1)))


def test_nanosecond_precision_survives():
    # 1 ns offsets must matter: a float64 parse of T0 would collapse them.
    ts = np.array([T0, T0 + 1000], dtype=np.int64)
    poses = np.stack([make_pose(0, [0, 0, 0]), make_pose(0, [1000, 0, 0])])
    out, _ = interpolate_poses(ts, poses, np.array([T0 + 1, T0 + 999], dtype=np.int64))
    np.testing.assert_allclose(out[:, 0, 3], [1.0, 999.0], atol=1e-6)


def test_rejects_unsorted_poses():
    ts = np.array([T0 + 10, T0], dtype=np.int64)
    with pytest.raises(ValueError):
        interpolate_poses(ts, np.stack([np.eye(4)] * 2), ts)


def test_load_global_pose_keeps_int64_and_sorts(tmp_path):
    rows = []
    for i, t in enumerate([T0 + 2, T0 + 1]):
        T = make_pose(30 * i, [i, 2 * i, 3 * i])
        rows.append(",".join([str(t)] + [repr(float(v)) for v in T[:3, :].ravel()]))
    csv = tmp_path / "global_pose.csv"
    csv.write_text("\n".join(rows) + "\n")
    ts, poses = load_global_pose(csv)
    assert ts.dtype == np.int64 and ts.tolist() == [T0 + 1, T0 + 2]
    np.testing.assert_allclose(poses[0], make_pose(30, [1, 2, 3]), atol=1e-12)
    np.testing.assert_allclose(poses[1, 3], [0, 0, 0, 1])


def test_list_scans_sorted_numerically(tmp_path):
    for t in [T0 + 20, T0 + 3, T0 + 100]:
        (tmp_path / f"{t}.bin").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    ts, paths = list_scans(tmp_path)
    assert ts.tolist() == [T0 + 3, T0 + 20, T0 + 100]
    assert [p.stem for p in paths] == [str(t) for t in ts]


def test_base_config_loads_and_test_split_is_isolated():
    cfg = load_config()
    assert round(2 * cfg.bev.range / cfg.bev.resolution) == 200
    assert not set(cfg.splits.test) & (set(cfg.splits.train) | set(cfg.splits.val))
