"""Sanity-check plots for phase 1. Figures go to figures/.

    python scripts/visualize.py traj  [--seqs KAIST01 ...] [--source raw|cache]
    python scripts/visualize.py bev   --seq KAIST01 [--n 6]
    python scripts/visualize.py pairs --seq KAIST01 [--n 4]

traj:  all trajectories, colored by sequence. --source raw reads global_pose.csv
       (works right after download); --source cache reads index.npz (keyframes).
bev:   n random cached BEVs, one row per sample, one column per channel.
pairs: n random (query, positive) pairs side by side. Needs
       cache/<SEQ>/labels.npz with key "positives": object array, positives[i]
       = int array of frame indices that are positives of frame i (your step 6).
       Can you tell by eye that each pair is the same place?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lc.config import PROJECT_ROOT, load_config, resolve
from lc.mulran import load_global_pose

FIG_DIR = PROJECT_ROOT / "figures"


def _save(fig, name: str):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def _load_index(cfg, seq: str):
    return np.load(resolve(cfg.data.cache) / seq / "index.npz")


def _load_bev(cfg, seq: str, ts: int) -> np.ndarray:
    return np.load(resolve(cfg.data.cache) / seq / "bev" / f"{ts}.npy").astype(np.float32)


def plot_traj(cfg, seqs, source):
    # Sequences of different places live in different map frames, so one subplot per place.
    places = {}
    for s in seqs:
        places.setdefault(s.rstrip("0123456789"), []).append(s)
    fig, axes = plt.subplots(1, len(places), figsize=(6 * len(places), 6), squeeze=False)
    for ax, (place, group) in zip(axes[0], places.items()):
        for s in group:
            if source == "raw":
                ts, poses = load_global_pose(resolve(cfg.data.root) / s / cfg.data.pose_file)
            else:
                index = _load_index(cfg, s)
                ts, poses = index["timestamps"], index["poses"]
            xy = poses[:, :2, 3]
            ax.plot(xy[:, 0], xy[:, 1], lw=0.8, label=f"{s} ({len(ts)})")
            ax.plot(*xy[0], "o", ms=4, color=ax.lines[-1].get_color())
        ax.set_title(f"{place} ({source})")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=8)
    _save(fig, f"traj_{source}.png")


def plot_bev(cfg, seq, n, rng):
    ts = _load_index(cfg, seq)["timestamps"]
    picks = rng.choice(len(ts), size=min(n, len(ts)), replace=False)
    names = cfg.bev.channels
    fig, axes = plt.subplots(len(picks), len(names), figsize=(3 * len(names), 3 * len(picks)),
                             squeeze=False)
    for r, i in enumerate(picks):
        bev = _load_bev(cfg, seq, int(ts[i]))
        for c in range(len(names)):
            ax = axes[r, c]
            im = ax.imshow(bev[c], origin="lower", cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046)
            if r == 0:
                ax.set_title(names[c])
            if c == 0:
                ax.set_ylabel(f"#{i}")
    _save(fig, f"bev_{seq}.png")


def plot_pairs(cfg, seq, n, rng):
    index = _load_index(cfg, seq)
    ts, xyz = index["timestamps"], index["poses"][:, :3, 3]
    positives = np.load(resolve(cfg.data.cache) / seq / "labels.npz", allow_pickle=True)["positives"]
    candidates = [i for i in range(len(ts)) if len(positives[i]) > 0]
    picks = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    fig, axes = plt.subplots(len(picks), 2, figsize=(7, 3.5 * len(picks)), squeeze=False)
    for r, q in enumerate(picks):
        p = int(rng.choice(positives[q]))
        dist = np.linalg.norm(xyz[q] - xyz[p])
        dt = (int(ts[p]) - int(ts[q])) * 1e-9
        for c, (i, tag) in enumerate([(q, "query"), (p, f"pos  d={dist:.1f} m  dt={dt:+.0f} s")]):
            ax = axes[r, c]
            ax.imshow(_load_bev(cfg, seq, int(ts[i]))[1], origin="lower", cmap="gray")  # density
            ax.set_title(f"{tag}  #{i}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    _save(fig, f"pairs_{seq}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["traj", "bev", "pairs"])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--seq")
    ap.add_argument("--source", choices=["raw", "cache"], default="raw")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    if args.mode == "traj":
        seqs = args.seqs or list(dict.fromkeys(cfg.splits.train + cfg.splits.val + cfg.splits.test))
        plot_traj(cfg, seqs, args.source)
    elif args.seq is None:
        ap.error(f"{args.mode} needs --seq")
    elif args.mode == "bev":
        plot_bev(cfg, args.seq, args.n, rng)
    else:
        plot_pairs(cfg, args.seq, args.n, rng)


if __name__ == "__main__":
    main()
