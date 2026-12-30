"""BEVPlace++ density images for the keyframes that preprocess.py already chose.

    python scripts/preprocess_bevplace.py KAIST01 KAIST03 Riverside01 KAIST02 DCC01

Writes cache_bevplace/<SEQ>/bev/<timestamp>.npy, (1, 201, 201) uint8. index.npz and the
label files are links to cache/, so both models use the same frames, poses and labels.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from lc.bevplace import bevplace_image
from lc.mulran import load_scan


def job(a):
    np.save(a[1], bevplace_image(load_scan(a[0]))[None])


if __name__ == "__main__":
    src, dst = ROOT / "cache", ROOT / "cache_bevplace"
    dst.mkdir(exist_ok=True)
    if not (dst / "labels").exists():
        (dst / "labels").symlink_to("../cache/labels")
    for seq in sys.argv[1:]:
        t, out = time.time(), dst / seq / "bev"
        out.mkdir(parents=True, exist_ok=True)
        if not (dst / seq / "index.npz").exists():
            (dst / seq / "index.npz").symlink_to(f"../../cache/{seq}/index.npz")
        idx = np.load(src / seq / "index.npz")
        todo = [(p, out / f"{s}.npy") for p, s in zip(idx["scan_files"], idx["timestamps"])]
        with ProcessPoolExecutor(8) as ex:
            list(ex.map(job, todo, chunksize=32))
        print(f"{seq}: {len(todo)} images, {time.time() - t:.0f} s", flush=True)
