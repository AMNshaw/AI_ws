"""Two-stage retrieval: the model proposes K candidates, Scan Context picks among them.

    python scripts/rerank.py --ckpt runs/exp4_cosine/last.pt --seqs DCC01 KAIST02

Compared at equal K with plain SC, whose own first stage is the ring key, because
SC also improves when it may look at more candidates. "union" gives SC the K/2
best of each source. "ceiling" = a correct frame is among the K candidates, i.e.
the best any second stage could reach. The top-1 score is the SC distance.
K = 25 is the setting fixed beforehand; the other K only show the trend.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from eval import load_or_make_sc
from lc.config import resolve
from lc.evaluate import evaluate, gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from lc.model import PlaceNet
from lc.scan_context import ring_key, sc_distance

SC_KW = dict(num_ring=20, num_sector=60, max_radius=80.0, lidar_height=2.0)
MAIN_K = 25


def rerank(cands: np.ndarray, descs: np.ndarray):
    """Order each query's candidates (-1 padded) by SC distance. Returns ranked, top-1 score."""
    ranked, score = np.full_like(cands, -1), np.full(len(cands), np.inf)
    for i, row in enumerate(cands):
        c = np.unique(row[row >= 0])                       # union lists may repeat a frame
        if len(c):
            d, _ = sc_distance(descs[i], descs[c])
            o = np.argsort(d, kind="stable")
            ranked[i, :len(c)], score[i] = c[o], d[o[0]]
    return ranked, score


def block_ci(diff: np.ndarray, block: int = 10, n_boot: int = 5000):
    """95 % interval of the mean of per-query differences; neighbours are correlated, so blocks."""
    n, rng = len(diff), np.random.default_rng(0)
    st = rng.integers(0, n - block + 1, (n_boot, n // block + 1))
    m = diff[(st[..., None] + np.arange(block)).reshape(n_boot, -1)].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/exp4_cosine/last.pt")
    ap.add_argument("--seqs", nargs="+", default=["DCC01", "KAIST02"])
    ap.add_argument("--k", type=int, nargs="+", default=[10, 25, 50, 100])
    args = ap.parse_args()
    ckpt = torch.load(resolve(args.ckpt), weights_only=False)
    mc = ckpt["config"]["model"]
    model = PlaceNet(dim=mc["dim"], pretrained=False, gem_p=mc["gem_p"]).cuda()
    model.load_state_dict(ckpt["model"])
    cache = resolve(ckpt["config"]["data"]["cache"])

    for seq in args.seqs:
        d = load_seq(cache, seq)
        xy, ts = d["xy"], d["timestamps"]
        gt = gt_revisits(xy, d["yaw"], ts, 5.0, 30.0)
        mask, top = time_gap_mask(ts, 30.0), max(args.k)
        scans = np.load(cache / seq / "index.npz")["scan_files"]
        descs = load_or_make_sc(cache / seq, scans, SC_KW, False, 4)
        e = embed_files(model, d["files"])
        by_model, s_model = knn(e, e, top_n=top, mask=mask)
        # Ring keys are not unit vectors, so rank them by Euclidean distance as SC does.
        keys = ring_key(descs)
        kd = np.linalg.norm(keys[:, None] - keys[None], axis=2)
        kd[~np.asarray(torch.as_tensor(mask).cpu(), dtype=bool)] = np.inf
        by_key = np.argsort(kd, axis=1, kind="stable")[:, :top]
        by_key = np.where(np.isfinite(np.take_along_axis(kd, by_key, 1)), by_key, -1)

        def ok(ranked):
            return np.where(ranked >= 0, np.linalg.norm(xy[np.maximum(ranked, 0)] - xy[:, None], axis=2), np.inf) <= 5.0

        print(f"\n{seq}\n| method | K | all | same | reverse | F1max | ceiling all | ceiling reverse |")
        print("|---|---|---|---|---|---|---|---|")
        rev, sub = gt["is_revisit"], {"all": gt["is_revisit"], "same": gt["direction"] == 1, "reverse": gt["direction"] == 2}
        top1 = {}

        def row(name, k, ranked, score, cands):
            hit = ok(ranked)[:, 0]
            ceil = ok(cands).any(1)
            top1[name, k] = hit
            f1 = evaluate(np.pad(ranked, ((0, 0), (0, 100)), constant_values=-1), score, xy, gt, 5.0)["all"]["f1max"]
            print(f"| {name} | {k} | " + " | ".join(f"{hit[m].mean():.3f}" for m in sub.values())
                  + f" | {f1:.3f} | {ceil[rev].mean():.3f} | {ceil[sub['reverse']].mean():.3f} |")

        row("model only", 1, by_model, np.asarray(s_model), by_model[:, :1])
        for k in args.k:
            half = np.concatenate([by_model[:, :k - k // 2], by_key[:, :k // 2]], axis=1)
            for name, c in (("SC (ring key)", by_key[:, :k]), ("model + SC", by_model[:, :k]), ("union + SC", half)):
                t0 = time.time()
                r, s = rerank(c, descs)
                row(name, k, r, s, c)
        print(f"second stage: {(time.time() - t0) / len(xy) * 1e3:.1f} ms per query at K={k}")
        for a, b in ((("model + SC", MAIN_K), ("SC (ring key)", MAIN_K)), (("model + SC", MAIN_K), ("SC (ring key)", 10)),
                     (("model + SC", MAIN_K), ("model only", 1)), (("union + SC", MAIN_K), ("SC (ring key)", MAIN_K))):
            for n in ("all", "reverse"):
                diff = top1[a][sub[n]].astype(float) - top1[b][sub[n]]
                lo, hi = block_ci(diff)
                print(f"{a} - {b}, {n}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
