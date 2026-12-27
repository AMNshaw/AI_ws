"""Evaluate Scan Context.

    python scripts/eval.py --seq DCC01 [--num-candidates 10] [--brute-force]
                           [--lidar-height 2.0] [--recompute]
    python scripts/eval.py --query KAIST03 --database KAIST01 KAIST02   # cross-session (val)

Single-sequence loop protocol by default; with --query/--database, queries from
one drive retrieve from other drives of the same place (no time gap).

Descriptors are cached at cache/<SEQ>/sc_<params>.npy (computed from the raw
.bin listed in index.npz, NOT from the BEV: SC needs 80 m range, BEV is +-40 m).
Results (ranked lists, scores, metrics) go to runs/sc_<SEQ>_<tag>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tqdm import tqdm

from lc.config import load_config, resolve
from lc.evaluate import (db_mask_fn, evaluate, format_table, gt_cross_session, gt_revisits,
                         wrap_deg, yaw_of)
from lc.mulran import load_scan
from lc.scan_context import make_sc, retrieve


def _sc_job(path, **kw):
    return make_sc(load_scan(path), **kw)


def load_or_make_sc(seq_cache: Path, files, sc_kw: dict, recompute: bool, workers: int):
    tag = "_".join(f"{k}{v}" for k, v in sorted(sc_kw.items()))
    out = seq_cache / f"sc_{tag}.npy"
    if out.exists() and not recompute:
        return np.load(out)
    with Pool(workers) as pool:
        descs = list(tqdm(pool.imap(partial(_sc_job, **sc_kw), files, chunksize=16),
                          total=len(files), desc="scan context"))
    descs = np.stack(descs).astype(np.float32)
    np.save(out, descs)
    return descs


def cross_session(args, cfg):
    cache = resolve(cfg.data.cache)
    sc_kw = dict(num_ring=20, num_sector=60, max_radius=80.0, lidar_height=args.lidar_height)

    def merge(seqs):
        xy, yaw, descs = [], [], []
        for s in seqs:
            index = np.load(cache / s / "index.npz")
            xy.append(index["poses"][:, :2, 3])
            yaw.append(yaw_of(index["poses"]))
            descs.append(load_or_make_sc(cache / s, index["scan_files"], sc_kw, args.recompute,
                                         cfg.preprocess.workers))
        return np.concatenate(xy), np.concatenate(yaw), np.concatenate(descs)

    q_xy, q_yaw, q_d = merge(args.query)
    db_xy, db_yaw, db_d = merge(args.database)
    M = len(db_d)
    # one array [database; queries]: query rows may retrieve database rows only
    allowed = np.arange(M + len(q_d)) < M
    none = np.zeros_like(allowed)
    top_n = max(1, int(np.ceil(0.01 * M)))
    ranked, score, shift = retrieve(np.concatenate([db_d, q_d]), lambda i: allowed if i >= M else none,
                                    args.num_candidates, top_n=top_n, brute_force=args.brute_force)
    ranked, score = ranked[M:], score[M:]
    gt = gt_cross_session(q_xy, q_yaw, db_xy, db_yaw, args.true_dist)
    res = evaluate(ranked, score, q_xy, gt, args.true_dist, db_xy=db_xy, k_1pct=top_n)
    mode = "brute" if args.brute_force else f"rk{args.num_candidates}"
    print(f"Scan Context cross-session {args.query} -> {args.database}, {mode}, lidar_height {args.lidar_height}")
    print(format_table(res))
    run = resolve("runs") / f"sc_{'+'.join(args.query)}_to_{'+'.join(args.database)}_{mode}_h{args.lidar_height}"
    run.mkdir(parents=True, exist_ok=True)
    summary = {k: ({kk: vv for kk, vv in v.items() if kk != "pr"} if isinstance(v, dict) else v)
               for k, v in res.items()}
    (run / "metrics.json").write_text(json.dumps({"args": vars(args), **summary}, indent=2))
    print(f"saved {run}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seq", default="DCC01")
    ap.add_argument("--num-candidates", type=int, default=10)
    ap.add_argument("--brute-force", action="store_true")
    ap.add_argument("--lidar-height", type=float, default=2.0)
    ap.add_argument("--min-gap", type=float, default=30.0)
    ap.add_argument("--true-dist", type=float, default=5.0)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--query", nargs="*", help="cross-session: query sequences")
    ap.add_argument("--database", nargs="*", help="cross-session: database sequences")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.query:
        return cross_session(args, cfg)
    seq_cache = resolve(cfg.data.cache) / args.seq
    index = np.load(seq_cache / "index.npz")
    ts, poses = index["timestamps"], index["poses"]          # poses = T_world_lidar
    xy, yaw = poses[:, :2, 3], yaw_of(poses)

    sc_kw = dict(num_ring=20, num_sector=60, max_radius=80.0, lidar_height=args.lidar_height)
    descs = load_or_make_sc(seq_cache, index["scan_files"], sc_kw, args.recompute,
                            cfg.preprocess.workers)
    print(f"{args.seq}: {len(descs)} keyframes, descriptor {descs.shape[1:]}")

    gt = gt_revisits(xy, yaw, ts, args.true_dist, args.min_gap)
    top_n = max(25, int(np.ceil(0.01 * len(ts))))
    ranked, score, shift = retrieve(descs, db_mask_fn(ts, args.min_gap), args.num_candidates,
                                    top_n=top_n, brute_force=args.brute_force)
    res = evaluate(ranked, score, xy, gt, args.true_dist)

    mode = "brute" if args.brute_force else f"rk{args.num_candidates}"
    print(f"\nScan Context, {mode}, lidar_height {args.lidar_height}")
    print(format_table(res))

    # Shift-convention check: on correct top-1 matches, SC yaw should equal GT yaw.
    ok = gt["is_revisit"] & (np.linalg.norm(xy[np.maximum(ranked[:, 0], 0)] - xy, axis=1)
                             <= args.true_dist) & (ranked[:, 0] >= 0)
    gt_dyaw = wrap_deg(np.degrees(yaw[ok] - yaw[ranked[ok, 0]]))
    sc_dyaw = wrap_deg(shift[ok] * 360.0 / descs.shape[2])
    err = np.abs(wrap_deg(sc_dyaw - gt_dyaw))
    print(f"\nyaw check on {ok.sum()} correct top-1: |SC yaw - GT yaw| "
          f"p50 {np.median(err):.1f} deg, p90 {np.percentile(err, 90):.1f} deg "
          f"(1 sector = {360 / descs.shape[2]:.0f} deg)")

    run = resolve("runs") / f"sc_{args.seq}_{mode}_h{args.lidar_height}"
    run.mkdir(parents=True, exist_ok=True)
    np.savez(run / "results.npz", ranked=ranked, score=score, shift=shift,
             **{f"gt_{k}": v for k, v in gt.items()})
    summary = {k: ({kk: vv for kk, vv in v.items() if kk != "pr"} if isinstance(v, dict) else v)
               for k, v in res.items()}
    (run / "metrics.json").write_text(json.dumps({"args": vars(args), **summary}, indent=2))
    print(f"\nsaved {run}")


if __name__ == "__main__":
    main()
