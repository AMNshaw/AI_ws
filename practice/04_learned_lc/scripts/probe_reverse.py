"""Why does Scan Context fail on opposite-direction (reverse) revisits?

    python scripts/probe_reverse.py --seq DCC01

Each P-function answers one question and prints it first (see
docs/stage1_data_pipeline.md section 9). Needs scripts/eval.py to have cached the
descriptors (it computes them if missing).

P0  Which sectors are empty (blind spot) in the sensor frame?
P1  Prefilter: where does the GT match rank by ring key? (same vs reverse)
P2  Descriptor: SC distance of the GT pair (oracle), and its best shift
P3  Blind spot: give same-direction pairs the column overlap of a reverse pair
P4  Lateral offset: SC distance vs lateral offset, same vs reverse at equal offset
P5  lio_slam_shaw replication: fast align sign, +-3 window, mirrored candidate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.spatial import cKDTree

from eval import load_or_make_sc
from lc.config import load_config, resolve
from lc.evaluate import db_mask_fn, gt_revisits, wrap_deg, yaw_of
from lc.scan_context import ring_key, sc_distance, sc_distance_all_shifts, sector_key

S = 60


def pct(a, qs=(10, 50, 90)):
    a = np.asarray(a, float)
    return " ".join(f"p{q} {np.percentile(a, q):.3f}" for q in qs) if len(a) else "-"


def p0_blind_sectors(descs):
    print("\n[P0] Fraction of frames whose sector column is non-empty (sensor frame, 6 deg/sector)")
    occ = (descs > 0).any(axis=1).mean(axis=0)            # (S,)
    for a in range(0, S, 10):
        print("   " + "  ".join(f"{(s * 6):3d}-{s * 6 + 6:3d}deg {occ[s]:.2f}" for s in range(a, a + 10)))
    blind = np.flatnonzero(occ < 0.5)
    print(f"   sectors < 50% occupied: {blind.tolist()} -> {len(blind)} of {S}")
    return blind


def p1_ringkey_rank(descs, gt, mask, dir_names):
    print("\n[P1] Rank of the GT-nearest frame in the ring-key ordering (0 = first); "
          "inside top-10 = survives the C++ prefilter")
    keys = ring_key(descs)
    rank = np.full(len(descs), -1)
    for i in np.flatnonzero(gt["is_revisit"]):
        db = np.flatnonzero(mask(i))
        kd = np.linalg.norm(keys[db] - keys[i], axis=1)
        rank[i] = int((kd < np.linalg.norm(keys[gt["nn"][i]] - keys[i])).sum())
    for code, name in dir_names:
        r = rank[gt["direction"] == code]
        print(f"   {name:8s} n={len(r):4d}  top-10 {np.mean(r < 10):.3f}  top-50 {np.mean(r < 50):.3f}"
              f"  median rank {np.median(r):.0f}")


def oracle_pairs(descs, gt):
    """SC distance, best shift and overlap (n_eff) of every query vs its GT-nearest frame."""
    idx = np.flatnonzero(gt["is_revisit"])
    d, s, neff = np.zeros(len(idx)), np.zeros(len(idx), int), np.zeros(len(idx))
    for k, i in enumerate(idx):
        c = descs[gt["nn"][i]][None]
        d[k], s[k] = (x[0] for x in sc_distance(descs[i], c))
        qm, cm = (descs[i] > 0).any(0), (c[0] > 0).any(0)
        neff[k] = (qm & np.roll(cm, -s[k])).sum()
    return idx, d, s, neff


def p2_oracle(descs, gt, dir_names, thr):
    print(f"\n[P2] GT pair (query vs its GT-nearest frame): SC distance, overlap, shift "
          f"(accept threshold = same-direction F1max thr {thr:.3f})")
    idx, d, s, neff = oracle_pairs(descs, gt)
    dirn = gt["direction"][idx]
    for code, name in dir_names:
        m = dirn == code
        sh = wrap_deg(s[m] * 6.0)
        print(f"   {name:8s} dist {pct(d[m])}   below thr {np.mean(d[m] <= thr):.3f}   "
              f"n_eff median {np.median(neff[m]):.0f}/{S}   |shift| median {np.median(np.abs(sh)):.0f} deg")
    return idx, d, s, neff


def p3_overlap_equalize(descs, gt, blind):
    print("\n[P3] Same-direction GT pairs: also blank the query sectors a REVERSE candidate "
          "would be blind in (blind + 180 deg). If distance rises to the reverse level, "
          "lost overlap explains the gap")
    idx = np.flatnonzero(gt["direction"] == 1)
    opp = (blind + S // 2) % S
    d0, d1 = [], []
    for i in idx:
        c = descs[gt["nn"][i]][None]
        d0.append(sc_distance(descs[i], c)[0][0])
        q = descs[i].copy()
        q[:, opp] = 0
        d1.append(sc_distance(q, c)[0][0])
    print(f"   original      {pct(d0)}")
    print(f"   blanked {len(opp):2d}    {pct(d1)}")


def p4_lateral(descs, gt, xy, yaw, mask, dir_names):
    print("\n[P4] Every (query, db frame) pair within 5 m: SC distance by |lateral offset| "
          "(perpendicular to query heading). Same vs reverse at EQUAL offset")
    tree = cKDTree(xy)
    rows = []                                              # (dir, |lat|, dist)
    for i in np.flatnonzero(gt["is_revisit"]):
        allowed = mask(i)
        js = np.array([j for j in tree.query_ball_point(xy[i], 5.0) if allowed[j]])
        dy = wrap_deg(np.degrees(yaw[i] - yaw[js]))
        dirn = np.where(np.abs(dy) < 45, 1, np.where(np.abs(dy) > 135, 2, 3))
        delta = xy[js] - xy[i]
        lat = np.abs(-np.sin(yaw[i]) * delta[:, 0] + np.cos(yaw[i]) * delta[:, 1])
        dist, _ = sc_distance(descs[i], descs[js])
        rows += list(zip(dirn, lat, dist))
    rows = np.array(rows)
    bins = [0, 1, 2, 3, 4, 5]
    print("   |lat| m   " + "   ".join(f"{name:>22s}" for _, name in dir_names[:2]))
    for lo, hi in zip(bins[:-1], bins[1:]):
        cells = []
        for code, _ in dir_names[:2]:
            m = (rows[:, 0] == code) & (rows[:, 1] >= lo) & (rows[:, 1] < hi)
            cells.append(f"n={m.sum():5d} med {np.median(rows[m, 2]):.3f}" if m.any() else " " * 22)
        print(f"   {lo}-{hi}      " + "   ".join(f"{c:>22s}" for c in cells))
    # lateral offset of the GT-nearest pair per query
    print("   GT-nearest pair |lateral| per query:")
    for code, name in dir_names[:2]:
        m = gt["direction"] == code
        i = np.flatnonzero(m)
        delta = xy[gt["nn"][i]] - xy[i]
        lat = np.abs(-np.sin(yaw[i]) * delta[:, 0] + np.cos(yaw[i]) * delta[:, 1])
        print(f"     {name:8s} {pct(lat)}  (m)")


# ----- P5: replicate lio_slam_shaw/src/loop_closure_detector/scan_context_manager.cpp -----

def cpp_distance(q, c, half_range=3, fix_sign=False, full=False):
    """distanceBtnSC as written in C++. Returns (dist, shift in OUR convention).

    C++ fastAlignUsingVkey picks s* = argmin_s sum_c (vk1[c] - vk2[(c+s)%S])^2,
    i.e. our convention. But it then scores circshift(sc2, s), and
    circshift(m, n)[:, (c+n)%S] = m[:, c]  ->  compares q[:, c] with c2[:, (c-s)%S],
    i.e. OUR shift -s. So the window is centred on -s*, not s*.
    """
    d_all = sc_distance_all_shifts(q, c[None])[0]          # d_all[s] in our convention
    if full:
        s = int(d_all.argmin())
        return d_all[s], s
    vq, vc = sector_key(q), sector_key(c)
    s_star = int(np.argmin([((vq - np.roll(vc, -s)) ** 2).sum() for s in range(S)]))
    centre = s_star if fix_sign else -s_star
    window = [(centre + k) % S for k in range(-half_range, half_range + 1)]
    s = min(window, key=lambda w: d_all[w])
    return d_all[s], s


def cpp_retrieve(descs, mask, mirror=True, **kw):
    keys = ring_key(descs)
    N = len(descs)
    top1, score, used_mirror = np.full(N, -1), np.full(N, np.inf), np.zeros(N, bool)
    for i in range(N):
        db = np.flatnonzero(mask(i))
        if not len(db):
            continue
        cand = db[np.argsort(((keys[db] - keys[i]) ** 2).sum(1), kind="stable")[:10]]
        for j in cand:
            d, _ = cpp_distance(descs[i], descs[j], **kw)
            if d < score[i]:
                top1[i], score[i], used_mirror[i] = j, d, False
            if mirror:
                d, _ = cpp_distance(descs[i], descs[j][:, ::-1], **kw)   # rowwise().reverse()
                if d < score[i]:
                    top1[i], score[i], used_mirror[i] = j, d, True
    return top1, score, used_mirror


def p5_cpp(descs18, gt, xy, mask, dir_names, thr=0.30):
    print(f"\n[P5] lio_slam_shaw replication (lidar_height 1.8, top-10 ring key, "
          f"accept dist < {thr}). Counts = accepted AND correct (<5 m), per direction")
    idx, _, s_or, _ = oracle_pairs(descs18, gt)
    rev = gt["direction"][idx] == 2
    sstar = []
    for i in idx[rev]:
        vq, vc = sector_key(descs18[i]), sector_key(descs18[gt["nn"][i]])
        sstar.append(int(np.argmin([((vq - np.roll(vc, -s)) ** 2).sum() for s in range(S)])))
    sstar = wrap_deg(np.array(sstar) * 6.0)
    print(f"   reverse GT pairs: sector-key fast-align s* -> |yaw| "
          f"within 30 deg of 0: {np.mean(np.abs(sstar) <= 30):.2f}, within 30 deg of 180: "
          f"{np.mean(np.abs(sstar) >= 150):.2f}  (true |yaw| is ~180 for all)")
    variants = [
        ("C++ as written (sign bug, +-3, mirror)", dict(mirror=True)),
        ("  no mirror", dict(mirror=False)),
        ("  sign fixed, mirror", dict(mirror=True, fix_sign=True)),
        ("  sign fixed, no mirror", dict(mirror=False, fix_sign=True)),
        ("  full shift search, no mirror", dict(mirror=False, full=True)),
    ]
    rev_all = gt["is_revisit"]
    for name, kw in variants:
        top1, score, um = cpp_retrieve(descs18, mask, **kw)
        ok = (top1 >= 0) & (np.linalg.norm(xy[np.maximum(top1, 0)] - xy, axis=1) <= 5.0)
        acc = score < thr
        cells = [f"{n}: R@1 {ok[gt['direction'] == c].mean():.3f}, acc&ok {(acc & ok & (gt['direction'] == c)).sum():3d}"
                 for c, n in dir_names[:2]]
        print(f"   {name:38s} " + " | ".join(cells) +
              f" | FP {(acc & ~ok).sum():3d} | mirror wins {(um & acc).sum():3d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seq", default="DCC01")
    ap.add_argument("--skip-cpp", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seq_cache = resolve(cfg.data.cache) / args.seq
    index = np.load(seq_cache / "index.npz")
    ts, poses = index["timestamps"], index["poses"]
    xy, yaw = poses[:, :2, 3], yaw_of(poses)
    kw = dict(num_ring=20, num_sector=S, max_radius=80.0)
    descs = load_or_make_sc(seq_cache, index["scan_files"], {**kw, "lidar_height": 2.0}, False,
                            cfg.preprocess.workers)
    gt = gt_revisits(xy, yaw, ts)
    mask = db_mask_fn(ts)
    dir_names = [(1, "same"), (2, "reverse")]

    blind = p0_blind_sectors(descs)
    p1_ringkey_rank(descs, gt, mask, dir_names)
    p2_oracle(descs, gt, dir_names, thr=0.25)
    p3_overlap_equalize(descs, gt, blind)
    p4_lateral(descs, gt, xy, yaw, mask, dir_names)
    if not args.skip_cpp:
        descs18 = load_or_make_sc(seq_cache, index["scan_files"], {**kw, "lidar_height": 1.8},
                                  False, cfg.preprocess.workers)
        p5_cpp(descs18, gt, xy, mask, dir_names)


if __name__ == "__main__":
    main()
