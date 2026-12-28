"""Check that every sequence in the config is downloaded and consistent.

    python scripts/check_dataset.py [--config configs/base.yaml]

Per sequence: pose file present, scan count, disk size, time ranges, and how
many scans fall outside the pose time range (those get dropped later).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lc.config import load_config, resolve
from lc.mulran import list_scans, load_global_pose


def dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


def check_sequence(seq_dir: Path, cfg) -> bool:
    name = seq_dir.name
    pose_path = seq_dir / cfg.data.pose_file
    scan_dir = seq_dir / cfg.data.scan_dir
    problems = []
    if not seq_dir.is_dir():
        print(f"  {name:12s} MISSING ({seq_dir})")
        return False
    if not pose_path.is_file():
        problems.append(f"no {cfg.data.pose_file}")
    if not scan_dir.is_dir():
        problems.append(f"no {cfg.data.scan_dir}/")
    if problems:
        print(f"  {name:12s} INCOMPLETE: {', '.join(problems)}")
        return False

    pose_ts, _ = load_global_pose(pose_path)
    scan_ts, _ = list_scans(scan_dir)
    if len(scan_ts) == 0:
        print(f"  {name:12s} INCOMPLETE: 0 scans in {cfg.data.scan_dir}/")
        return False
    outside = np.sum((scan_ts < pose_ts[0]) | (scan_ts > pose_ts[-1]))
    dur_pose = (pose_ts[-1] - pose_ts[0]) * 1e-9
    dur_scan = (scan_ts[-1] - scan_ts[0]) * 1e-9
    hz_pose = (len(pose_ts) - 1) / dur_pose if dur_pose > 0 else float("nan")
    hz_scan = (len(scan_ts) - 1) / dur_scan if dur_scan > 0 else float("nan")
    print(
        f"  {name:12s} OK  {dir_size_gb(seq_dir):6.1f} GB  "
        f"poses {len(pose_ts):6d} ({hz_pose:5.1f} Hz, {dur_pose:6.0f} s)  "
        f"scans {len(scan_ts):6d} ({hz_scan:5.1f} Hz, {dur_scan:6.0f} s)  "
        f"outside pose range: {outside}"
    )
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg.data.root)
    print(f"data root: {root}")

    all_ok = True
    for split in ("train", "val", "dev", "test"):
        print(f"[{split}]")
        for seq in getattr(cfg.splits, split, []):
            all_ok &= check_sequence(root / seq, cfg)
    train, val, test = map(set, (cfg.splits.train, cfg.splits.val, cfg.splits.test))
    dev = set(getattr(cfg.splits, "dev", []))
    for a, b, msg in [(test, train | val | dev, "test also in train/val/dev"),
                      (dev, train, "dev also in train"), (val, train, "val also in train")]:
        if a & b:
            print(f"ERROR: {msg}: {sorted(a & b)}")
            all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
