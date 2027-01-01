"""Reference answers for the C++ port: every step of BEVPlace++ on real DCC01 scans.

    python scripts/export_golden.py            # writes runs/bevplace_ft/golden/

Raw little-endian files, no header, so C++ can read them with one fread. Scan k:
    k_points.bin       float32 (N, 3)        input cloud, lidar frame
    k_image.bin        uint8   (201, 201)    bevplace_image(points)
    k_corners.bin      float32 (K, 2)        pixel (col, row)
    k_descriptor.bin   float32 (8192,)       from ONNX Runtime in Python
    k_feature_map.bin  float32 (128, 26, 26)
pairs.txt: query scan, candidate scan, then yaw [rad], x, y [m] of the query in the
candidate's lidar frame, first as estimated (corners + RANSAC), then by ground truth.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch

from compare_start_pose import setup
from export_onnx import session
from lc.bev_pose import corners, relative_pose, sample
from lc.bevplace import bevplace_image
from lc.mulran import load_scan

PAIRS = 10

if __name__ == "__main__":
    out = ROOT / "runs/bevplace_ft/golden"
    out.mkdir(exist_ok=True)
    _, index, _, q, c, rev, truth = setup("DCC01")
    pick = np.flatnonzero(rev)[:: rev.sum() // PAIRS][:PAIRS]
    net, feat = session(ROOT / "runs/bevplace_ft/bevplace.onnx", 4), {}
    for k in sorted({*q[pick], *c[pick]}):
        p = load_scan(index["scan_files"][k])[:, :3]
        img = bevplace_image(p)
        desc, fmap = net.run(None, {"image": img[None, None].astype(np.float32)})
        px = corners(img)
        for name, a in (("points", p), ("image", img), ("corners", px), ("descriptor", desc), ("feature_map", fmap)):
            a.tofile(out / f"{k}_{name}.bin")
        feat[k] = px, sample(torch.from_numpy(fmap[0]), px)
    rng = np.random.default_rng(0)
    with open(out / "pairs.txt", "w") as f:
        for i in pick:
            yaw, t, _ = relative_pose(*feat[q[i]], *feat[c[i]], rng)
            f.write(f"{q[i]} {c[i]} " + " ".join(f"{v:.6f}" for v in (yaw, *t, *truth[i])) + "\n")
    print(f"{len(feat)} scans, {len(pick)} reverse pairs in {out}")
    print((out / "pairs.txt").read_text())
