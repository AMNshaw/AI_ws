"""Tests for load_scan, select_keyframes, make_bev, labels.  Run: pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from lc.bev import DENSITY_CAP, INTENSITY_MAX, Z_MAX, Z_MIN, make_bev
from lc.labels import build_labels, csr_row
from lc.mulran import OUSTER_POINTS, load_scan, select_keyframes


def write_scan(path, pts):
    full = np.zeros((OUSTER_POINTS, 4), np.float32)
    full[: len(pts)] = pts
    full.tofile(path)


def test_load_scan_drops_no_return_and_ego_points(tmp_path):
    f = tmp_path / "1.bin"
    write_scan(f, [[10, 0, 1, 50], [1.0, 1.0, 0, 9], [0, 0, 5, 1]])  # far, ego (r=1.4), z-only
    pts = load_scan(f)
    assert pts.dtype == np.float32
    np.testing.assert_allclose(pts, [[10, 0, 1, 50]])  # (0,0,5) has r=0 -> ego filter


def test_load_scan_rejects_wrong_size(tmp_path):
    f = tmp_path / "1.bin"
    np.zeros(100, np.float32).tofile(f)
    with pytest.raises(ValueError):
        load_scan(f)


def test_keyframes_measure_from_last_kept():
    xy = np.stack([np.arange(0, 10, 0.5), np.zeros(20)], axis=1)  # 0.5 m steps
    assert select_keyframes(xy, 1.5).tolist() == [0, 3, 6, 9, 12, 15, 18]
    assert select_keyframes(np.zeros((50, 2)), 1.5).tolist() == [0]  # parked car -> one frame
    assert select_keyframes(np.zeros((0, 2)), 1.5).size == 0


def test_bev_cell_layout_and_channels():
    pts = np.array([
        [-39.9, -39.9, Z_MAX, 300],            # bottom-left cell
        [-39.9, -39.9, Z_MIN, 100],            # same cell: max height wins, intensity averages
        [10.1, 0.1, 0.0, 5 * INTENSITY_MAX],   # col 125, row 100; intensity clipped
        [45.0, 0.0, 0.0, 1.0],                 # outside range: dropped
    ], np.float32)
    bev = make_bev(pts)
    assert bev.shape == (3, 200, 200) and bev.dtype == np.float32
    assert bev[0, 0, 0] == pytest.approx(1.0)
    assert bev[1, 0, 0] == pytest.approx(np.log1p(2) / np.log1p(DENSITY_CAP))
    assert bev[2, 0, 0] == pytest.approx(200 / INTENSITY_MAX)
    assert bev[2, 100, 125] == pytest.approx(1.0)
    assert (bev[1] > 0).sum() == 2
    assert bev.min() >= 0 and bev.max() <= 1


def test_bev_empty_cloud_is_all_zero():
    assert not make_bev(np.zeros((0, 4), np.float32)).any()


def test_labels_positive_ambiguous_negative():
    xy = np.array([[0, 0], [5, 0], [15, 0], [30, 0]], float)
    lab = build_labels(xy, pos_dist=10, neg_dist=25)
    assert csr_row(lab["pos_ptr"], lab["pos_idx"], 0).tolist() == [1]          # self excluded
    assert csr_row(lab["nonneg_ptr"], lab["nonneg_idx"], 0).tolist() == [0, 1, 2]  # 15 m: ambiguous
    assert 3 not in csr_row(lab["nonneg_ptr"], lab["nonneg_idx"], 0)         # 30 m: negative


def test_extrinsic_yaw180_points_lidar_x_backward():
    from lc.config import load_config
    from lc.mulran import base_to_lidar, make_transform

    T = base_to_lidar(load_config())
    np.testing.assert_allclose(T[:3, 3], [1.7042, -0.021, 1.8047])
    # lidar +x axis expressed in base frame points to the vehicle's rear (-x)
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [-1, 0, 0], atol=0.01)
    # a point 10 m along lidar +x lands ~8.3 m behind the base origin
    assert (T @ [10, 0, 0, 1])[0] == pytest.approx(1.7042 - 10, abs=0.1)
    # roll/pitch/yaw convention: pure yaw rotates about z only
    np.testing.assert_allclose(make_transform([0, 0, 0], [0, 0, 90])[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
