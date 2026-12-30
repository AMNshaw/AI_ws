"""BEVPlace++ checkpoint -> TorchScript file for LibTorch (C++), checked against Python.

    python scripts/export_torchscript.py --ckpt runs/bevplace_ft/last.pt --out runs/bevplace_ft/bevplace.ts

Input (B, 1, 201, 201) float32, pixel values 0..255; output (B, 8192), unit length.
Also writes <out>.check.npz with real images and their descriptors, so that the C++
side can be tested against the same numbers.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch

from lc.bevplace import load_checkpoint
from lc.infer import load_seq

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/bevplace_ft/last.pt")
    ap.add_argument("--out", default="runs/bevplace_ft/bevplace.ts")
    a = ap.parse_args()
    net = load_checkpoint(ROOT / a.ckpt)[0].eval()
    x = torch.from_numpy(np.stack([np.load(f) for f in load_seq(ROOT / "cache_bevplace", "DCC01")["files"][::400]])).float().cuda()
    with torch.no_grad():
        # script, not trace: a trace would freeze the batch size and the device
        torch.jit.script(net).save(str(ROOT / a.out))
        want = net(x)
        for dev in ("cuda", "cpu"):
            ts = torch.jit.load(str(ROOT / a.out), map_location=dev)
            y = x.to(dev)
            for _ in range(3):
                got = ts(y[:1])
            t = time.time()
            for i in range(5):
                ts(y[i:i + 1]).sum().item()
            ms = (time.time() - t) * 200
            print(f"{dev}: largest descriptor error {(ts(y).to(want) - want).norm(dim=1).max():.2e}, {ms:.0f} ms per scan")
    np.savez(ROOT / (a.out + ".check.npz"), image=x.cpu().numpy(), descriptor=want.cpu().numpy())
    print(f"{a.out}: {(ROOT / a.out).stat().st_size / 1e6:.1f} MB")
