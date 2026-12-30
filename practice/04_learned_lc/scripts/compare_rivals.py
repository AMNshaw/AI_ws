"""Zero-shot comparison with public models: BEVPlace++ and OverlapTransformer (both KITTI weights).

    python scripts/compare_rivals.py check   --rivals DIR   # adapters vs the authors' KITTI scans
    python scripts/compare_rivals.py extract --rivals DIR   # descriptors -> runs/rivals/
    python scripts/compare_rivals.py report                 # tables

DIR holds bevplace/src (zjuluolun/BEVPlace2), ot/src (haomo-ai/OverlapTransformer)
and ot_w/ot.pth.tar (its KITTI weights). Their code is imported, not copied
(OverlapTransformer is GPL-3.0). Only the input images are rebuilt here.

Rule fixed before the first result: adopt a rival only if its reverse Recall@5 is at
least 0.05 above exp4 on BOTH drives, its union with SC also beats exp4's, and same
direction does not get clearly worse. DCC02 is never touched.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np
import torch

from lc.mulran import load_scan

SEQS = ("KAIST02", "DCC01")
OUT = ROOT / "runs" / "rivals"


# ---------------------------------------------------------------- input images
def bevplace_image(p: np.ndarray, r: float = 40.0, g: float = 0.4) -> np.ndarray:
    """gen_bev_images.py: 0.4 m voxel centroids, counted per 0.4 m column -> (201, 201) uint8."""
    p = p[(np.abs(p[:, :3]) < r).all(1), :3].astype(np.float64)
    vox = np.floor((p - (p.min(0) - g / 2)) / g).astype(np.int64)      # Open3D's voxel origin
    key = (vox[:, 0] * 4096 + vox[:, 1]) * 4096 + vox[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    c = np.stack([np.bincount(inv, p[:, k]) / cnt for k in range(2)], 1)
    half, n = int(np.floor(r / g)), 2 * int(np.floor(r / g)) + 1
    col = half - np.floor(c[:, 1] / g).astype(np.int64)
    row = half - np.floor(c[:, 0] / g).astype(np.int64)
    ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    img = np.minimum(np.bincount(row[ok] * n + col[ok], minlength=n * n), 10).reshape(n, n)
    return np.rint(img / img.max() * 255).astype(np.uint8)


def range_image(p: np.ndarray, up: float = 3.0, down: float = -25.0, max_range: float = 80.0,
                H: int = 64, W: int = 900) -> np.ndarray:
    """utils.range_projection: nearest range per pixel, -1 = empty -> (64, 900) float32."""
    d = np.linalg.norm(p[:, :3], axis=1)
    p, d = p[(d > 0) & (d < max_range)], d[(d > 0) & (d < max_range)]
    x = 0.5 * (-np.arctan2(p[:, 1], p[:, 0]) / np.pi + 1.0)
    y = 1.0 - (np.degrees(np.arcsin(p[:, 2] / d)) - down) / (up - down)
    x = np.clip(np.floor(x * W), 0, W - 1).astype(int)
    y = np.clip(np.floor(y * H), 0, H - 1).astype(int)
    img, o = np.full((H, W), -1.0, np.float32), np.argsort(-d)
    img[y[o], x[o]] = d[o]
    return img


def depth_png(img: np.ndarray) -> np.ndarray:
    """gen_depth_data.py stores the range as an 8-bit png: whole metres, empty = 0."""
    return np.rint(np.clip(img, 0, 255)).astype(np.uint8)


def job(path):
    p = load_scan(path)
    # "ot" keeps KITTI's field of view (a pixel row means the same angle as in training),
    # "ot_fov" uses the OS1-64's own +-16.6 deg (no beams lost, but rows mean other angles).
    return bevplace_image(p), depth_png(range_image(p)), depth_png(range_image(p, 16.6, -16.6))


# ---------------------------------------------------------------- networks
def load_bevplace(d: Path):
    import torchvision.models as tvm
    sys.path.insert(0, str(d / "bevplace/src"))
    real = tvm.resnet34
    tvm.resnet34 = lambda pretrained=False, **k: real(weights=None)     # no ImageNet download
    from REIN import REIN
    net = REIN()
    tvm.resnet34 = real
    f = next((d / "bevplace/src/runs").glob("*/model_best.pth.tar"))
    # The file also holds one numpy number (its best score, unused here) under numpy 1's
    # name, which numpy 2 renamed; a stand-in keeps the load in weights_only mode.
    import _codecs

    def scalar(*_):
        return None
    scalar.__module__, scalar.__qualname__ = "numpy.core.multiarray", "scalar"
    safe = [scalar, np.dtype, type(np.dtype("f8")), type(np.dtype("f4")), _codecs.encode]
    with torch.serialization.safe_globals(safe):                       # still weights_only
        sd = torch.load(f, map_location="cpu", weights_only=True)["state_dict"]
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    net = net.cuda().eval()

    def run(img):                                                      # /256, 3 equal channels
        x = torch.from_numpy(img).cuda().float()[:, None].repeat(1, 3, 1, 1) / 256
        return net(x)[2]
    return run


def load_ot(d: Path):
    src = d / "ot/src"
    sys.path.insert(0, str(src))
    # Its training-data reader needs OpenCV and is not used for inference.
    for m in ("tools", "tools.read_samples"):
        sys.modules[m] = types.ModuleType(m)
    sys.modules["tools.read_samples"].read_one_need_from_seq = None
    from modules.overlap_transformer import featureExtracter
    net = featureExtracter(channels=1, use_transformer=True)
    net.load_state_dict(torch.load(d / "ot_w/ot.pth.tar", map_location="cpu", weights_only=True)["state_dict"])
    net = net.cuda().eval()
    return lambda img: net(torch.from_numpy(img).cuda().float()[:, None])


@torch.no_grad()
def run_all(f, imgs, bs):
    return torch.cat([f(imgs[i:i + bs]).float().cpu() for i in range(0, len(imgs), bs)]).numpy()


# ---------------------------------------------------------------- commands
def check(d: Path):
    """The authors' three KITTI 00 scans: 0 and 5 are close, 15 is further along the road."""
    P = [np.fromfile(d / f"ot/src/demo/scans/{k:06d}.bin", np.float32).reshape(-1, 4) for k in (0, 5, 15)]
    c, s = np.cos(np.pi * 0.9), np.sin(np.pi * 0.9)
    turned = P[0].copy()
    turned[:, :2] = P[0][:, :2] @ np.array([[c, s], [-s, c]], np.float32)
    P.append(turned)
    sys.path.insert(0, str(d / "ot/src/tools/utils"))
    src = (d / "ot/src/tools/utils/utils.py").read_text()
    ns = {"np": np}
    exec(src[src.index("def range_projection"):src.index("def gen_normal_map")], ns)   # their own function
    same = np.mean(ns["range_projection"](P[0])[0] == range_image(P[0]))
    print(f"range image: {same:.5f} of the pixels equal to the authors' function")
    for name, f, mk in (("bevplace", load_bevplace(d), bevplace_image),
                        ("ot", load_ot(d), lambda p: depth_png(range_image(p)))):
        e = run_all(f, np.stack([mk(p) for p in P]), 4)
        print(name, e.shape, "norms", np.linalg.norm(e, axis=1).round(3), "distance to scan 0: frame 5 / 15 / itself turned 162 deg",
              np.linalg.norm(e[1:] - e[0], axis=1).round(3))


def extract(d: Path):
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {"bevplace": (load_bevplace(d), 0, 16), "ot": (load_ot(d), 1, 64)}
    nets["ot_fov"] = (nets["ot"][0], 2, 64)
    for seq in SEQS:
        scans = np.load(ROOT / "cache" / seq / "index.npz")["scan_files"]
        t = time.time()
        with ProcessPoolExecutor(8) as ex:
            imgs = [np.stack(a) for a in zip(*ex.map(job, scans, chunksize=16))]
        print(seq, len(scans), f"images {time.time() - t:.0f} s", flush=True)
        for name, (f, k, bs) in nets.items():
            e = run_all(f, imgs[k], bs)
            with torch.no_grad():
                f(imgs[k][:1]); torch.cuda.synchronize(); t = time.time()
                for i in range(50):
                    f(imgs[k][i:i + 1])
                torch.cuda.synchronize()
            print(f"  {name} {e.shape} finite {np.isfinite(e).all()} {(time.time() - t) * 20:.1f} ms per scan (network only)", flush=True)
            np.save(OUT / f"{name}_{seq}.npy", e)


def report():
    from eval import load_or_make_sc
    from lc.evaluate import evaluate, gt_revisits
    from lc.infer import embed_files, knn, load_seq, time_gap_mask
    from lc.model import PlaceNet
    from lc.scan_context import ring_key
    from rerank import SC_KW, block_ci, rerank

    ck = torch.load(ROOT / "runs/exp4_cosine/last.pt", weights_only=False)
    mc = ck["config"]["model"]
    ours = PlaceNet(dim=mc["dim"], pretrained=False, gem_p=mc["gem_p"]).cuda()
    ours.load_state_dict(ck["model"])
    K, half = 25, 13                                                   # as in experiment 7
    for seq in SEQS:
        d = load_seq(ROOT / "cache", seq)
        xy, ts = d["xy"], d["timestamps"]
        gt, mask = gt_revisits(xy, d["yaw"], ts, 5.0, 30.0), time_gap_mask(ts, 30.0)
        sc = load_or_make_sc(ROOT / "cache" / seq, np.load(ROOT / "cache" / seq / "index.npz")["scan_files"], SC_KW, False, 4)
        same, rev = gt["direction"] == 1, gt["direction"] == 2
        hits = lambda r: np.where(r >= 0, np.linalg.norm(xy[np.maximum(r, 0)] - xy[:, None], axis=2), np.inf) <= 5.0
        key, _ = knn(ring_key(sc).astype(np.float32), ring_key(sc).astype(np.float32), 100, mask)
        r_sc, s_sc = rerank(key[:, :K], sc)
        emb = {"exp4 (ours)": embed_files(ours, d["files"])}
        emb |= {n: np.load(OUT / f"{n}_{seq}.npy") for n in ("bevplace", "ot", "ot_fov")}
        alone, union, top5 = {"SC": (r_sc, s_sc)}, {}, {}
        for n, e in emb.items():
            r, s = knn(e, e, 100, mask)
            alone[n] = (r, np.asarray(s))
            union[f"{n} + SC"] = rerank(np.concatenate([r[:, :half], key[:, :K - half]], 1), sc)
        print(f"\n{seq}: same n={same.sum()}, reverse n={rev.sum()}\n| method | R@1 same | R@1 rev | R@5 same | R@5 rev | F1max |\n|---|---|---|---|---|---|")
        for n, (r, s) in (alone | union).items():
            h = hits(r); top5[n] = h[:, :5].any(1)
            f1 = evaluate(np.pad(r, ((0, 0), (0, 100)), constant_values=-1), s, xy, gt, 5.0)["all"]["f1max"]
            print(f"| {n} | {h[same, 0].mean():.3f} | {h[rev, 0].mean():.3f} | {top5[n][same].mean():.3f} | {top5[n][rev].mean():.3f} | {f1:.3f} |")
        for n in ("bevplace", "ot", "ot_fov"):
            for a, b in ((n, "exp4 (ours)"), (f"{n} + SC", "exp4 (ours) + SC")):
                for w, m in (("reverse", rev), ("same", same)):
                    x = top5[a][m].astype(float) - top5[b][m]
                    lo, hi = block_ci(x)
                    print(f"R@5 {w}: {a} - {b}: {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "extract", "report"])
    ap.add_argument("--rivals", type=Path)
    a = ap.parse_args()
    report() if a.cmd == "report" else {"check": check, "extract": extract}[a.cmd](a.rivals.resolve())
