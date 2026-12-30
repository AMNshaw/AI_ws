"""Did fine-tuning help? BEVPlace++ before (KITTI weights) and after, next to exp4 and SC.

    python scripts/compare_finetune.py --ckpt runs/bevplace_ft/last.pt

Rule fixed before training: training worked if reverse Recall@5 rises by at least 0.05 on
DCC01 (unseen place), also rises on KAIST02, and same direction does not get worse.
Recall@5 because the SLAM checks five candidates with GICP. DCC02 is never touched.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch

from eval import load_or_make_sc
from lc.bevplace import BEVPlace, build_model
from lc.evaluate import evaluate, gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from lc.scan_context import ring_key
from rerank import SC_KW, block_ci, rerank

K, HALF = 25, 13                                                       # as in experiment 7


def load(ckpt):
    c = torch.load(ckpt, weights_only=False)                           # our own checkpoint
    m = dict(c["config"]["model"], pretrained=False, weights=None)
    net = build_model(m).cuda()
    net.load_state_dict(c["model"])
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bevplace_ft/last.pt")
    a = ap.parse_args()
    nets = {"exp4": (load(ROOT / "runs/exp4_cosine/last.pt"), "cache"),
            "before": (BEVPlace(ROOT / "runs/bevplace_kitti/model_best.pth.tar").cuda(), "cache_bevplace"),
            "after": (load(ROOT / a.ckpt), "cache_bevplace")}
    for seq in ("KAIST02", "DCC01"):
        d = load_seq(ROOT / "cache", seq)
        xy, ts, yaw = d["xy"], d["timestamps"], d["yaw"]
        gt, mask = gt_revisits(xy, yaw, ts, 5.0, 30.0), time_gap_mask(ts, 30.0)
        sc = load_or_make_sc(ROOT / "cache" / seq, np.load(ROOT / "cache" / seq / "index.npz")["scan_files"], SC_KW, False, 4)
        same, rev = gt["direction"] == 1, gt["direction"] == 2
        rk = ring_key(sc).astype(np.float32)
        key = knn(rk, rk, 100, mask)[0]
        res = {"SC": rerank(key[:, :K], sc)}
        for n, (net, cache) in nets.items():
            e = embed_files(net, load_seq(ROOT / cache, seq)["files"], batch_size=64)
            r, s = knn(e, e, 100, mask)
            res[n] = (r, np.asarray(s))
            res[f"{n} + SC"] = rerank(np.concatenate([r[:, :HALF], key[:, :K - HALF]], 1), sc)
        print(f"\n{seq}: same n={same.sum()}, reverse n={rev.sum()}\n| method | R@1 same | R@1 rev | R@5 same | R@5 rev | F1max |\n|---|---|---|---|---|---|")
        t5 = {}
        for n, (r, s) in res.items():
            h = np.where(r >= 0, np.linalg.norm(xy[np.maximum(r, 0)] - xy[:, None], axis=2), np.inf) <= 5.0
            t5[n] = h[:, :5].any(1)
            f1 = evaluate(np.pad(r, ((0, 0), (0, 100)), constant_values=-1), s, xy, gt, 5.0)["all"]["f1max"]
            print(f"| {n} | {h[same, 0].mean():.3f} | {h[rev, 0].mean():.3f} | {t5[n][same].mean():.3f} | {t5[n][rev].mean():.3f} | {f1:.3f} |")
        for x, y in (("after", "before"), ("after", "exp4"), ("after + SC", "before + SC"), ("after + SC", "exp4 + SC")):
            for w, m in (("reverse", rev), ("same", same)):
                diff = t5[x][m].astype(float) - t5[y][m]
                lo, hi = block_ci(diff)
                print(f"R@5 {w}: {x} - {y}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        v = xy[gt["nn"]] - xy
        lat = np.abs(-np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1])
        for lo, hi in ((0, 2), (2, 3.5), (3.5, 5.1)):
            m = rev & (lat >= lo) & (lat < hi)
            print(f"reverse R@5, lateral {lo}-{hi} m, n={m.sum()}: " + "  ".join(f"{n} {t5[n][m].mean():.3f}" for n in nets))


if __name__ == "__main__":
    main()
