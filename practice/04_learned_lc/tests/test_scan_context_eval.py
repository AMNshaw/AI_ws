"""Tests for lc/scan_context.py and lc/evaluate.py.  Run: pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lc.evaluate import db_mask_fn, evaluate, gt_revisits, pr_curve, wrap_deg
from lc.scan_context import make_sc, retrieve, ring_key, sc_distance


def rotz(points, deg):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    out = points.copy()
    out[:, :3] = points[:, :3] @ R.T
    return out


def random_scene(seed=0, n=5000):
    rng = np.random.default_rng(seed)
    r = rng.uniform(3, 70, n)
    a = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(-1.9, 8, n)
    return np.stack([r * np.cos(a), r * np.sin(a), z, np.zeros(n)], 1).astype(np.float32)


def test_make_sc_cell_and_empty():
    # one point at r=10 m (ring 2 of 20 at 80 m), azimuth 100 deg (sector 16), z=1
    p = np.array([[10 * np.cos(np.radians(100)), 10 * np.sin(np.radians(100)), 1.0, 0]], np.float32)
    d = make_sc(p, lidar_height=2.0)
    assert d.shape == (20, 60)
    assert d[2, 16] == np.float32(3.0) and (d > 0).sum() == 1


def test_make_sc_below_ground_cell_is_not_empty():
    p = np.array([[10.0, 0.5, -2.5, 0]], np.float32)       # lifted z = -0.5
    assert (make_sc(p, lidar_height=2.0) > 0).sum() == 1


def test_shift_convention_matches_yaw():
    """Query frame yawed by +psi w.r.t. candidate -> points appear rotated by -psi
    -> shift s = psi / 6 deg (the convention scripts/eval.py checks against GT)."""
    cand = random_scene()
    for psi in (0, 90, 180, -60):
        q = rotz(cand, -psi)
        dist, shift = sc_distance(make_sc(q), make_sc(cand)[None])
        assert dist[0] < 0.02
        assert abs(wrap_deg(shift[0] * 6 - psi)) <= 6


def test_mirror_is_not_rotation():
    """rowwise().reverse() (columns flipped) = azimuth reflection: unlike a 180 deg
    rotation it is not reachable by any column shift of an asymmetric scene."""
    s = random_scene()
    a = np.arctan2(s[:, 1], s[:, 0]) % (2 * np.pi)
    r = np.hypot(s[:, 0], s[:, 1])
    # A "wall" whose range grows with azimuth (a spiral). Column cosine is blind to a
    # column's overall scale, so the asymmetry must be in the radial SHAPE of a column.
    s[:, 2] = np.where(np.abs(r - (10 + 50 * a / (2 * np.pi))) < 4, 6.0, -1.9)
    cand = make_sc(s)
    assert sc_distance(make_sc(rotz(s, 180)), cand[None])[0][0] < 0.02
    assert sc_distance(cand[:, ::-1].copy(), cand[None])[0][0] > 0.1


def test_ring_key_yaw_invariant():
    s = random_scene()
    np.testing.assert_allclose(ring_key(make_sc(s)), ring_key(make_sc(rotz(s, 90))), atol=0.3)


def test_db_mask_uses_int64_gap():
    ts = np.array([0, 10, 40, 41], dtype=np.int64) * 10**9 + 1_560_000_000 * 10**9
    m = db_mask_fn(ts, 30.0)
    assert m(2).tolist() == [True, True, False, False]   # 40-0, 40-10 >= 30
    assert m(1).tolist() == [False] * 4


def test_evaluate_toy_loop():
    # drive out along x then back along x in the opposite direction, 60 s later
    xy = np.array([[0, 0], [100, 0], [0, 0.5], [200, 0]], float)
    yaw = np.array([0, 0, np.pi, 0])
    ts = np.array([0, 10, 70, 80], dtype=np.int64) * 10**9
    gt = gt_revisits(xy, yaw, ts)
    assert gt["is_revisit"].tolist() == [False, False, True, False]
    assert gt["direction"][2] == 2                      # reverse
    ranked = np.full((4, 1), -1)
    ranked[2, 0], ranked[3, 0] = 0, 1                   # query 2 correct, query 3 a false loop
    score = np.array([np.inf, np.inf, 0.1, 0.2])
    res = evaluate(ranked, score, xy, gt)
    assert res["all"]["recall@1"] == 1.0 and res["reverse"]["n"] == 1
    assert np.isnan(res["same"]["recall@1"])
    assert res["all"]["f1max"] == 1.0 and res["all"]["f1max_thr"] == 0.1


def test_pr_curve_counts():
    score = np.array([0.1, 0.2, 0.3, 0.4])
    ok = np.array([True, False, True, False])
    pos = np.array([True, True, True, False])
    pr = pr_curve(score, ok, pos, pos)
    np.testing.assert_allclose(pr["precision"], [1, 0.5, 2 / 3, 0.5])
    np.testing.assert_allclose(pr["recall"], [1 / 3, 1 / 3, 2 / 3, 2 / 3])


def test_retrieve_finds_rotated_revisit():
    scenes = [random_scene(k) for k in range(5)]
    descs = np.stack([make_sc(s) for s in scenes] + [make_sc(rotz(scenes[2], 180))])
    ranked, score, shift = retrieve(descs, lambda i: np.arange(6) < i, num_candidates=3, top_n=5)
    assert ranked[5, 0] == 2 and shift[5] == 30 and score[5] < 0.02


def test_cross_session_gt_and_separate_database():
    from lc.evaluate import gt_cross_session
    q_xy = np.array([[0.0, 0.0], [100.0, 0.0], [500.0, 0.0]])
    q_yaw = np.radians([0.0, 180.0, 0.0])
    db_xy = np.array([[1.0, 0.0], [102.0, 0.0], [50.0, 0.0]])
    db_yaw = np.radians([0.0, 0.0, 0.0])
    gt = gt_cross_session(q_xy, q_yaw, db_xy, db_yaw, true_dist=5.0)
    assert gt["nn"].tolist() == [0, 1, -1]
    assert gt["direction"].tolist() == [1, 2, 0]
    ranked = np.array([[0], [2], [1]])            # query 1 retrieves the wrong frame
    score = np.array([0.1, 0.2, 0.3])
    res = evaluate(ranked, score, q_xy, gt, 5.0, db_xy=db_xy, k_1pct=1)
    assert res["same"]["recall@1"] == 1.0 and res["reverse"]["recall@1"] == 0.0
    assert res["all"]["n"] == 2
