"""Sanity-check plots for phase 1. Figures go to figures/.

    python scripts/visualize.py traj  [--seqs KAIST01 ...] [--source raw|cache]
    python scripts/visualize.py bev   --seq KAIST01 [--n 6]
    python scripts/visualize.py pairs --labels train_KAIST [--n 4] [--min-dt 30]
    python scripts/visualize.py map   --seq DCC01 [--radius 40] [--center auto|x,y]

traj:  all trajectories, colored by sequence. --source raw reads global_pose.csv
       (works right after download); --source cache reads index.npz (keyframes).
bev:   n random cached BEVs, one row per sample, one column per channel.
pairs: n random (query, positive) revisit pairs side by side, from
       cache/labels/<NAME>.npz (scripts/build_labels.py). Can you tell by eye
       that each pair is the same place?
map:   top-down local map: every keyframe near one spot, transformed into the
       world frame and stacked. Checks pose + interpolation + extrinsic at once:
       if any is wrong, walls seen on different passes show up doubled. Left
       panel uses NO extrinsic (pretends GT pose is the lidar pose) for contrast.
       --center auto picks the spot visited by the most separate passes.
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
from lc.labels import csr_row
from lc.mulran import load_global_pose, load_scan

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


def plot_pairs(cfg, labels_name, n, rng, min_dt):
    """Random (query, positive) pairs. Prefers positives from another sequence,
    else from the same sequence but >= min_dt seconds apart (a real revisit, not
    the next frame of the same drive)."""
    lab = np.load(resolve(cfg.data.cache) / "labels" / f"{labels_name}.npz")
    seqs, sid, ts, xy = lab["seqs"], lab["seq_id"], lab["timestamps"], lab["xy"]

    def revisits(q):
        p = csr_row(lab["pos_ptr"], lab["pos_idx"], q)
        cross = p[sid[p] != sid[q]]
        if len(cross):
            return cross
        return p[np.abs(ts[p] - ts[q]) * 1e-9 >= min_dt]

    candidates = [q for q in rng.permutation(len(ts)) if len(revisits(q))][:n]
    if not candidates:
        print(f"no revisit pairs in {labels_name} (min_dt {min_dt} s)")
        return
    fig, axes = plt.subplots(len(candidates), 2, figsize=(7, 3.6 * len(candidates)), squeeze=False)
    for r, q in enumerate(candidates):
        p = int(rng.choice(revisits(q)))
        dist = np.linalg.norm(xy[q] - xy[p])
        dt = (int(ts[p]) - int(ts[q])) * 1e-9
        for c, (i, tag) in enumerate([(q, "query"), (p, f"pos d={dist:.1f} m dt={dt:+.0f} s")]):
            ax = axes[r, c]
            bev = _load_bev(cfg, str(seqs[sid[i]]), int(ts[i]))
            ax.imshow(bev[1], origin="lower", cmap="gray")  # density
            ax.set_title(f"{tag}\n{seqs[sid[i]]} #{lab['frame'][i]}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    _save(fig, f"pairs_{labels_name}.png")


def _passes(ts: np.ndarray, gap_s: float = 30.0) -> np.ndarray:
    """Label frames into passes: a new pass starts after a time gap > gap_s."""
    order = np.argsort(ts)
    new = np.r_[True, np.diff(ts[order]) * 1e-9 > gap_s]
    out = np.empty(len(ts), dtype=np.int64)
    out[order] = np.cumsum(new) - 1
    return out


def plot_map(cfg, seq, radius, center, res=0.1):
    from scipy.spatial import cKDTree

    index = _load_index(cfg, seq)
    ts, files = index["timestamps"], index["scan_files"]
    lidar, base = index["poses"], index["base_poses"]
    xy = lidar[:, :2, 3]

    if center == "auto":
        tree = cKDTree(xy)
        n_pass = [len(np.unique(_passes(ts[nb]))) for nb in tree.query_ball_point(xy, r=15.0)]
        c = xy[int(np.argmax(n_pass))]
    else:
        c = np.array([float(v) for v in center.split(",")])
    sel = np.flatnonzero(np.linalg.norm(xy - c, axis=1) < radius)
    passes = _passes(ts[sel])
    print(f"  center ({c[0]:.1f}, {c[1]:.1f}); {len(sel)} keyframes in {passes.max() + 1} passes")

    origin = np.r_[c, 0.0]                     # subtract before float32: UTM is ~4e6 m
    size = int(round(2 * radius / res))
    clouds = {"no extrinsic (pose = lidar)": [], "with extrinsic": []}
    pass_pts = []
    for k, f in zip(sel, files[sel]):
        p = load_scan(f)
        p = p[p[:, 2] > -1.0][::2, :3].astype(np.float64)   # drop ground: walls/trees show alignment
        for name, T in (("no extrinsic (pose = lidar)", base[k]), ("with extrinsic", lidar[k])):
            w = p @ T[:3, :3].T + (T[:3, 3] - origin)
            clouds[name].append(w)
        pass_pts.append(np.full(len(p), passes[np.searchsorted(sel, k)]))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
    for ax, (name, parts) in zip(axes[:2], clouds.items()):
        w = np.concatenate(parts)
        img, _, _ = np.histogram2d(w[:, 1], w[:, 0], bins=size, range=[[-radius, radius]] * 2)
        occupied = (img > 0).mean()
        ax.imshow(np.log1p(img), origin="lower", cmap="magma",
                  extent=[-radius, radius, -radius, radius])
        ax.set_title(f"{name}\noccupied cells {100 * occupied:.1f}% (lower = sharper)", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

    w = np.concatenate(clouds["with extrinsic"])
    pid = np.concatenate(pass_pts)
    m = (np.abs(w[:, 0]) < radius) & (np.abs(w[:, 1]) < radius)
    keep = np.random.default_rng(0).permutation(np.flatnonzero(m))[:400_000]
    axes[2].scatter(w[keep, 0], w[keep, 1], c=pid[keep], s=0.05, cmap="tab10",
                    vmin=0, vmax=9, rasterized=True)
    for q in np.unique(passes):
        t = lidar[sel[passes == q], :2, 3] - c
        axes[2].plot(t[:, 0], t[:, 1], "-", lw=1.5, color=plt.cm.tab10(q % 10), label=f"pass {q}")
    axes[2].set_xlim(-radius, radius)
    axes[2].set_ylim(-radius, radius)
    axes[2].set_aspect("equal")
    axes[2].set_title("with extrinsic, colored by pass (lines = lidar trajectory)", fontsize=10)
    axes[2].legend(fontsize=7, markerscale=10, loc="upper right")
    fig.suptitle(f"{seq} local map, {len(sel)} keyframes, no deskew", fontsize=11)
    _save(fig, f"map_{seq}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["traj", "bev", "pairs", "map"])
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--seq")
    ap.add_argument("--labels", help="labels name for pairs, e.g. train_KAIST")
    ap.add_argument("--min-dt", type=float, default=30.0)
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--center", default="auto", help="auto, or x,y in world (UTM) meters")
    ap.add_argument("--source", choices=["raw", "cache"], default="raw")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    if args.mode == "traj":
        seqs = args.seqs or list(dict.fromkeys(cfg.splits.train + cfg.splits.val + list(getattr(cfg.splits, "dev", [])) + cfg.splits.test))
        plot_traj(cfg, seqs, args.source)
    elif args.mode == "map":
        if args.seq is None:
            ap.error("map needs --seq")
        plot_map(cfg, args.seq, args.radius, args.center)
    elif args.mode == "bev":
        if args.seq is None:
            ap.error("bev needs --seq")
        plot_bev(cfg, args.seq, args.n, rng)
    else:
        if args.labels is None:
            ap.error("pairs needs --labels")
        plot_pairs(cfg, args.labels, args.n, rng, args.min_dt)


if __name__ == "__main__":
    main()
