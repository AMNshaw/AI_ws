"""Does BEVPlace++ still work on the thinned cloud that the SLAM keeps (0.7 m voxels)?

    python scripts/preprocess_bevplace.py --leaf 0.7 --min-range 0 --out cache_bevplace_slam KAIST02 DCC01
    python scripts/compare_sparse.py cache_bevplace cache_bevplace_slam

The first cache is the reference. Query and database always come from the same cache.
Rule fixed before the first result: the thinned cloud is good enough if, on BOTH drives,
reverse Recall@5 and the share of reverse pairs GICP aligns (2 m, 5 deg) each drop by at
most 0.05, and the same-direction ones by at most 0.01. GICP itself gets the full scans,
so only the start pose differs. DCC02 is never touched.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np

from compare_start_pose import MAP_FRAMES, bev_starts, errors, setup
from lc.bevplace import load_checkpoint
from lc.evaluate import evaluate, gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from rerank import block_ci


def gicp(work, tag, index, T, ts, q, c, start, truth):
    """Share of pairs that GICP aligns from `start`; jobs as in compare_start_pose.py."""
    with open(work / "frames.txt", "w") as f:
        for p, M in zip(index["scan_files"], T):
            f.write(p + " " + " ".join(f"{v:.9f}" for v in M[:3].ravel()) + "\n")
    with open(work / f"jobs_{tag}.txt", "w") as f:
        for i, j, p in zip(q, c, start):
            allowed = int((ts <= ts[i] - 30_000_000_000).sum())
            lo = max(0, min(j - MAP_FRAMES // 2, allowed - MAP_FRAMES))
            near = range(lo, min(lo + MAP_FRAMES, allowed))
            f.write(f"{i} {j} {p[0]:.6f} {p[1]:.4f} {p[2]:.4f} {len(near)} {' '.join(map(str, near))}\n")
    subprocess.run(["nice", str(ROOT / "tools/build/gicp_verify"), "frames.txt", f"jobs_{tag}.txt", f"{tag}.csv", "--init-xy"],
                   cwd=work, check=True, stdout=subprocess.DEVNULL)
    R = np.genfromtxt(work / f"{tag}.csv", delimiter=",", names=True)
    e, y = errors(np.column_stack([R["yaw"], R["x"], R["y"]]), truth)
    return (e <= 2) & (y <= 5)


def main():
    caches = sys.argv[1:]
    net = load_checkpoint(ROOT / "runs/bevplace_ft/last.pt")[0].eval()
    for seq in ("KAIST02", "DCC01"):
        d, index, T, q, c, prev, truth = setup(seq)
        xy, ts = d["xy"], d["timestamps"]
        gt, mask = gt_revisits(xy, d["yaw"], ts, 5.0, 30.0), time_gap_mask(ts, 30.0)
        dirs = {"reverse": (gt["direction"] == 2, prev), "same": (gt["direction"] == 1, ~prev)}
        work = ROOT / "runs" / f"sparse_{seq}"
        work.mkdir(parents=True, exist_ok=True)
        hit5, good = {}, {}
        for cache in caches:
            files = load_seq(ROOT / cache, seq)["files"]
            e = embed_files(net, files, batch_size=64)
            r, s = knn(e, e, 100, mask)
            h = np.where(r >= 0, np.linalg.norm(xy[np.maximum(r, 0)] - xy[:, None], axis=2), np.inf) <= 5.0
            f1 = evaluate(np.pad(r, ((0, 0), (0, 100)), constant_values=-1), np.asarray(s), xy, gt, 5.0)["all"]["f1max"]
            start = bev_starts(net, files, q, c)
            off, turn = errors(start, truth)
            hit5[cache], good[cache] = h[:, :5].any(1), gicp(work, cache, index, T, ts, q, c, start, truth)
            for w, (m, mp) in dirs.items():
                print(f"| {seq} {w} | {cache} | R@1 {h[m, 0].mean():.3f} | R@5 {hit5[cache][m].mean():.3f} | F1max (all) {f1:.3f} | "
                      f"start off p50 {np.median(off[mp]):.2f} p90 {np.percentile(off[mp], 90):.2f} m, {np.median(turn[mp]):.1f} deg | "
                      f"GICP aligned {good[cache][mp].mean():.3f} |", flush=True)
        for cache in caches[1:]:
            for w, (m, mp) in dirs.items():
                for n, v, k in (("R@5", hit5, m), ("GICP aligned", good, mp)):
                    diff = v[cache][k].astype(float) - v[caches[0]][k]
                    lo, hi = block_ci(diff)
                    print(f"{seq} {w} {n}: {cache} - {caches[0]}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)


if __name__ == "__main__":
    main()
