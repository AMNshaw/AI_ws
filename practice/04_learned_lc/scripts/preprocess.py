"""Build the per-sequence cache: index (timestamps + GT poses) and BEV .npy files.

    python scripts/preprocess.py [--config configs/base.yaml] [--seqs KAIST01 ...]
                                 [--index-only] [--overwrite]

Output, per sequence:
    cache/<SEQ>/index.npz   timestamps (K,) int64 ns, scan_files (K,) str,
                            poses (K, 4, 4)      T_world_lidar  <- use this (keyframes, labels, maps)
                            base_poses (K, 4, 4) T_world_base   (raw GT, interpolated)
    cache/<SEQ>/bev/<timestamp>.npy   (C, H, W) float16

Pipeline: list scans -> interpolate GT pose -> drop scans outside pose range
-> apply extrinsic (base -> lidar) -> select keyframes -> BEV. Re-running skips BEVs that already exist, so an
interrupted run can resume. --index-only stops after index.npz (useful to plot
trajectories before make_bev exists).

"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tqdm import tqdm

from lc.bev import make_bev
from lc.config import load_config, resolve
from lc.mulran import (base_to_lidar, interpolate_poses, list_scans, load_global_pose, load_scan,
                       select_keyframes)


def build_index(seq_dir: Path, cfg) -> dict:
    pose_ts, poses = load_global_pose(seq_dir / cfg.data.pose_file)
    scan_ts, scan_paths = list_scans(seq_dir / cfg.data.scan_dir)
    scan_poses, valid = interpolate_poses(pose_ts, poses, scan_ts)
    n_all = len(scan_ts)

    scan_ts, base_poses = scan_ts[valid], scan_poses[valid]
    scan_paths = [p for p, v in zip(scan_paths, valid) if v]
    lidar_poses = base_poses @ base_to_lidar(cfg)   # T_world_lidar = T_world_base @ T_base_lidar
    keep = select_keyframes(lidar_poses[:, :3, 3], cfg.keyframe.min_dist)

    print(
        f"  {seq_dir.name}: {n_all} scans -> {len(scan_ts)} in pose range "
        f"-> {len(keep)} keyframes (min_dist {cfg.keyframe.min_dist} m)"
    )
    return {
        "timestamps": scan_ts[keep],
        "poses": lidar_poses[keep],
        "base_poses": base_poses[keep],
        "scan_files": np.array([str(scan_paths[i]) for i in keep]),
    }


def _bev_job(item, out_dir: Path, rng: float, res: float, overwrite: bool):
    ts, scan_file = item
    out = out_dir / f"{ts}.npy"
    if out.exists() and not overwrite:
        return
    bev = make_bev(load_scan(scan_file), rng=rng, res=res)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, bev.astype(np.float16))
    tmp.rename(out)  # atomic: a killed run never leaves a half-written .npy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seqs", nargs="*", help="default: all train/val/test sequences")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root, cache = resolve(cfg.data.root), resolve(cfg.data.cache)
    seqs = args.seqs or list(dict.fromkeys(cfg.splits.train + cfg.splits.val + list(getattr(cfg.splits, "dev", [])) + cfg.splits.test))

    for seq in seqs:
        out_dir = cache / seq
        out_dir.mkdir(parents=True, exist_ok=True)
        index = build_index(root / seq, cfg)
        np.savez(out_dir / "index.npz", **index)
        if args.index_only:
            continue

        bev_dir = out_dir / "bev"
        bev_dir.mkdir(exist_ok=True)
        for stale in bev_dir.glob("*.tmp.npy"):
            stale.unlink()
        job = partial(_bev_job, out_dir=bev_dir, rng=cfg.bev.range,
                      res=cfg.bev.resolution, overwrite=args.overwrite)
        items = list(zip(index["timestamps"].tolist(), index["scan_files"].tolist()))
        with Pool(cfg.preprocess.workers) as pool:
            for _ in tqdm(pool.imap_unordered(job, items, chunksize=16),
                          total=len(items), desc=f"{seq} BEV"):
                pass


if __name__ == "__main__":
    main()
