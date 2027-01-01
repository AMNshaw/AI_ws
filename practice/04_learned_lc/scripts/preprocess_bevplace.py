"""BEVPlace++ density images for the keyframes that preprocess.py already chose.

    python scripts/preprocess_bevplace.py KAIST01 KAIST03 Riverside01 KAIST02 DCC01

Writes cache_bevplace/<SEQ>/bev/<timestamp>.npy, (1, 201, 201) uint8. index.npz and the
label files are links to cache/, so both models use the same frames, poses and labels.

    python scripts/preprocess_bevplace.py --leaf 0.7 --min-range 0 --out cache_bevplace_slam KAIST02 DCC01

makes the images from the cloud lio_slam_shaw keeps: thinned to 0.7 m voxels, car roof included.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from lc.bevplace import bevplace_image, voxel_centroids
from lc.mulran import load_scan


def job(a):
    scan, out, leaf, min_range = a
    p = load_scan(scan, min_range)[:, :3]
    np.save(out, bevplace_image(voxel_centroids(p, leaf) if leaf else p)[None])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs", nargs="+")
    ap.add_argument("--leaf", type=float, default=0.0, help="thin the cloud to this voxel size first, m")
    ap.add_argument("--min-range", type=float, default=2.5)
    ap.add_argument("--out", default="cache_bevplace")
    a = ap.parse_args()
    if a.out == "cache_bevplace" and (a.leaf or a.min_range != 2.5):
        ap.error("give --out: cache_bevplace holds the training images")
    src, dst = ROOT / "cache", ROOT / a.out
    dst.mkdir(exist_ok=True)
    if not (dst / "labels").exists():
        (dst / "labels").symlink_to("../cache/labels")
    for seq in a.seqs:
        t, out = time.time(), dst / seq / "bev"
        out.mkdir(parents=True, exist_ok=True)
        if not (dst / seq / "index.npz").exists():
            (dst / seq / "index.npz").symlink_to(f"../../cache/{seq}/index.npz")
        idx = np.load(src / seq / "index.npz")
        todo = [(p, out / f"{s}.npy", a.leaf, a.min_range) for p, s in zip(idx["scan_files"], idx["timestamps"])]
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(job, todo, chunksize=32))
        print(f"{seq}: {len(todo)} images, {time.time() - t:.0f} s", flush=True)
