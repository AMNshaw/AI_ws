"""BEVPlace++ checkpoint -> ONNX file for ONNX Runtime (C++), checked against PyTorch.

    python scripts/export_onnx.py --ckpt runs/bevplace_ft/last.pt --out runs/bevplace_ft/bevplace.onnx

Input "image" (1, 1, 201, 201) float32, pixel values 0..255; outputs "descriptor"
(1, 8192), unit length, and "feature_map" (1, 128, 26, 26), which lc/bev_pose.py reads at
the corners to get GICP's start pose. One scan at a time: the SLAM describes one keyframe at a time.
Also writes <out>.check.npz (images + PyTorch descriptors) to test the C++ side with.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from lc.bevplace import SIZE

OPSET = 17                                     # GridSample exists from 16 on


class FixedGrids(nn.Module):
    """The same network with every sampling grid stored as a constant. The image size never
    changes, so the grids do not either, and ONNX then needs no AffineGrid operator."""

    def __init__(self, net):
        super().__init__()
        self.encoder, self.pooling, rem = net.rem.encoder, net.pooling, net.rem
        with torch.no_grad():
            side = self.encoder(torch.zeros(1, 3, SIZE, SIZE)).shape[-1]
        up = SIZE // 4
        grid = lambda t, n: torch.cat([F.affine_grid(k[None], [1, 1, n, n], align_corners=True) for k in t])
        self.register_buffer("turn", grid(rem.turn, SIZE))
        self.register_buffer("back", grid(rem.back, side))
        self.register_buffer("up", grid(torch.eye(2, 3)[None], up))

    def forward(self, image):
        x = image.repeat(1, 3, 1, 1) / 256
        warp = lambda a, g: F.grid_sample(a, g, mode="bicubic", align_corners=True)
        out = None
        for k in range(self.turn.shape[0]):
            f = warp(self.encoder(warp(x, self.turn[k:k + 1])), self.back[k:k + 1])
            out = f if out is None else torch.maximum(out, f)
        return self.pooling(F.normalize(warp(out, self.up), dim=1)), out


def session(path, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def main():
    from lc.bevplace import load_checkpoint
    from lc.infer import load_seq
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bevplace_ft/last.pt")
    ap.add_argument("--out", default="runs/bevplace_ft/bevplace.onnx")
    a = ap.parse_args()
    out = ROOT / a.out
    net = load_checkpoint(ROOT / a.ckpt)[0].cpu().eval()
    files = load_seq(ROOT / "cache_bevplace", "DCC01")["files"][::60]
    x = torch.from_numpy(np.stack([np.load(f) for f in files])).float()
    fixed = FixedGrids(net).eval()
    with torch.no_grad():
        want = torch.cat([net(i[None]) for i in x]).numpy()
        want_map = torch.cat([net.rem.feature_map(i[None].expand(-1, 3, -1, -1) / 256) for i in x]).numpy()
        print(f"stored grids vs. original network: {np.abs(fixed(x[:1])[0].numpy() - want[:1]).max():.1e}")
        torch.onnx.export(fixed, (x[:1],), str(out), opset_version=OPSET, dynamo=False,
                          input_names=["image"], output_names=["descriptor", "feature_map"])
    onnx.checker.check_model(str(out), full_check=True)
    m = onnx.load(str(out))
    print(f"{a.out}: {out.stat().st_size / 1e6:.1f} MB, operators {sorted({n.op_type for n in m.graph.node})}")
    s = session(out, 4)
    got, got_map = (np.concatenate(o) for o in zip(*(s.run(None, {"image": i[None]}) for i in x.numpy())))
    err = np.linalg.norm(got - want, axis=1)
    d = np.linalg.norm(want[:, None] - want[None], axis=2)[~np.eye(len(want), dtype=bool)]
    print(f"{len(x)} real scans: descriptor error median {np.median(err):.1e}, largest {err.max():.1e} "
          f"(two different scans are {d.min():.2f} to {d.max():.2f} apart)")
    print(f"feature map: largest error {np.abs(got_map - want_map).max():.1e}, values up to {np.abs(want_map).max():.1f}")
    for t in (1, 2, 4, 8):
        s = session(out, t)
        s.run(None, {"image": x[:1].numpy()})
        ms = []
        for i in x[:12].numpy():
            t0 = time.perf_counter()
            s.run(None, {"image": i[None]})
            ms.append((time.perf_counter() - t0) * 1e3)
        print(f"{t} CPU threads: median {np.median(ms):.0f} ms, slowest {max(ms):.0f} ms")
    np.savez(str(out) + ".check.npz", image=x[::4].numpy(), descriptor=want[::4])


if __name__ == "__main__":
    main()
