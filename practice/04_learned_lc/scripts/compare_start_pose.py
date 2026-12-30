"""Which start pose is better for GICP: Scan Context's turn or BEVPlace++'s turn + shift?

    python scripts/compare_start_pose.py --seq DCC01 --part start    # start poses vs ground truth
    python scripts/compare_start_pose.py --seq DCC01 --part gicp     # GICP from each start

Pairs: every reverse revisit (and a sample of same-direction ones) with its nearest
earlier keyframe by ground truth, so retrieval plays no role here.
Rule fixed before the first result: BEVPlace++ wins if GICP ends within 2 m and 5 deg of
ground truth more often from its start on BOTH drives in reverse, and not less often in
the same direction. DCC02 is never touched.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch

from compare_finetune import load
from eval import load_or_make_sc
from lc.bev_pose import corners, relative_pose, sample
from lc.bevplace import BEVPlace
from lc.evaluate import gt_revisits
from lc.infer import load_seq
from lc.scan_context import sc_distance
from rerank import SC_KW, block_ci

MAP_FRAMES, SAME = 15, 150


def setup(seq):
    d = load_seq(ROOT / "cache_bevplace", seq)
    index = np.load(ROOT / "cache" / seq / "index.npz")
    gt = gt_revisits(d["xy"], d["yaw"], d["timestamps"], 5.0, 30.0)
    rev, same = np.flatnonzero(gt["direction"] == 2), np.flatnonzero(gt["direction"] == 1)
    q = np.concatenate([rev, np.sort(np.random.default_rng(0).choice(same, SAME, replace=False))])
    c = gt["nn"][q]
    T = index["poses"].copy()
    T[:, :3, 3] -= T[0, :3, 3]
    rel = np.linalg.inv(T[c]) @ T[q]                          # query lidar in the candidate's lidar frame
    truth = np.column_stack([np.arctan2(rel[:, 1, 0], rel[:, 0, 0]), rel[:, :2, 3]])
    return d, index, T, q, c, gt["direction"][q] == 2, truth


@torch.no_grad()
def bev_starts(net, files, q, c):
    img = {k: np.load(files[k])[0] for k in {*q, *c}}
    feat = {}
    for k, im in img.items():
        x = torch.from_numpy(im)[None, None].cuda().float().expand(-1, 3, -1, -1) / 256
        px = corners(im)
        feat[k] = px, sample(net.rem.feature_map(x)[0], px)
    rng, t0 = np.random.default_rng(0), time.time()
    out = np.array([(p[0], *p[1], p[2]) for p in (relative_pose(*feat[a], *feat[b], rng) for a, b in zip(q, c))])
    print(f"  corners per scan: median {np.median([len(f[0]) for f in feat.values()]):.0f}; "
          f"matching + RANSAC {(time.time() - t0) / len(q) * 1e3:.0f} ms per pair")
    return out


def errors(est, truth):
    return (np.linalg.norm(est[:, 1:3] - truth[:, 1:3], axis=1),
            np.abs((np.degrees(est[:, 0] - truth[:, 0]) + 180) % 360 - 180))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--part", choices=["start", "gicp"], required=True)
    a = ap.parse_args()
    d, index, T, q, c, rev, truth = setup(a.seq)
    work = ROOT / "runs" / f"start_pose_{a.seq}"
    work.mkdir(parents=True, exist_ok=True)
    if a.part == "start":
        sc = load_or_make_sc(ROOT / "cache" / a.seq, index["scan_files"], SC_KW, False, 4)
        turn = np.array([np.radians(sc_distance(sc[i], sc[[j]])[1][0] * 6.0) for i, j in zip(q, c)])
        z = np.zeros(len(q))
        starts = {"SC": np.column_stack([turn, z, z, z])}
        for name, net in (("BEVPlace++ KITTI", BEVPlace(ROOT / "runs/bevplace_kitti/model_best.pth.tar").cuda()),
                          ("BEVPlace++ tuned", load(ROOT / "runs/bevplace_ft/last.pt"))):
            starts[name] = bev_starts(net.eval(), d["files"], q, c)
        np.savez(work / "starts.npz", **starts)
        print(f"{a.seq}: {rev.sum()} reverse, {(~rev).sum()} same")
        for w, m in (("reverse", rev), ("same", ~rev)):
            for n, s in starts.items():
                e, y = errors(s[m], truth[m])
                print(f"| {w} | {n} | position off p50 {np.median(e):.2f} p90 {np.percentile(e, 90):.2f} m | yaw off p50 {np.median(y):.1f} "
                      f"p90 {np.percentile(y, 90):.1f} deg | within 1.5 m and 5 deg {((e < 1.5) & (y < 5)).mean():.3f} |")
        return
    starts = dict(np.load(work / "starts.npz"))
    s = starts["BEVPlace++ tuned"]
    run = {"SC": starts["SC"], "BEV turn only": np.column_stack([s[:, 0], 0 * s[:, 1:3]]), "BEV turn + shift": s}
    with open(work / "frames.txt", "w") as f:
        for p, M in zip(index["scan_files"], T):
            f.write(p + " " + " ".join(f"{v:.9f}" for v in M[:3].ravel()) + "\n")
    ts, res = d["timestamps"], {}
    for n, st in run.items():
        tag = n.replace(" ", "_").replace("+", "and")
        with open(work / f"jobs_{tag}.txt", "w") as f:
            for i, j, p in zip(q, c, st):
                allowed = int((ts <= ts[i] - 30_000_000_000).sum())        # as in verify_gicp.py
                lo = max(0, min(j - MAP_FRAMES // 2, allowed - MAP_FRAMES))
                near = range(lo, min(lo + MAP_FRAMES, allowed))
                f.write(f"{i} {j} {p[0]:.6f} {p[1]:.4f} {p[2]:.4f} {len(near)} {' '.join(map(str, near))}\n")
        subprocess.run(["nice", str(ROOT / "tools/build/gicp_verify"), "frames.txt", f"jobs_{tag}.txt", f"{tag}.csv", "--init-xy"],
                       cwd=work, check=True)
        R = np.genfromtxt(work / f"{tag}.csv", delimiter=",", names=True)
        e, y = errors(np.column_stack([R["yaw"], R["x"], R["y"]]), truth)
        good, acc = (e <= 2) & (y <= 5), R["inlier05"] >= 0.72             # the SLAM's gate
        res[n] = good
        for w, m in (("reverse", rev), ("same", ~rev)):
            print(f"| {a.seq} {w} n={m.sum()} | {n} | aligned right {good[m].mean():.3f} | right and accepted {(good & acc)[m].mean():.3f} | "
                  f"wrong but accepted {(~good & acc)[m].sum()} | {np.median(R['ms'][m]):.0f} ms |", flush=True)
    for x, yv in (("BEV turn + shift", "SC"), ("BEV turn + shift", "BEV turn only")):
        for w, m in (("reverse", rev), ("same", ~rev)):
            diff = res[x][m].astype(float) - res[yv][m]
            lo, hi = block_ci(diff)
            print(f"{a.seq} {w}, aligned right: {x} - {yv}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
