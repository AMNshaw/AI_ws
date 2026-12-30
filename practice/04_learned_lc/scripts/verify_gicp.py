"""Exp 8: does checking several candidates with GICP beat verifying only the first?

    python scripts/verify_gicp.py --seq DCC01 [--sample 60]     # run GICP (cached) and report
    python scripts/verify_gicp.py --seq DCC01 --report-only
    python scripts/verify_gicp.py --loops [--add-sc]            # DCC01 + KAIST02: accepted loops, SC control

Candidates: the first 5 of "union + SC" (scripts/rerank.py, K = 25) plus the
top-1 of plain SC with 10 ring-key candidates, which is what lio_slam_shaw uses.
Each is aligned by tools/gicp_verify with the SLAM's own settings against a local
map of the 15 keyframes around the candidate in time.

Local map: neighbours in TIME, not by distance as in the SLAM. Poses here are
ground truth; taking neighbours by distance would merge other passes with perfect
alignment, which a drifting SLAM cannot do. Frames newer than query - 30 s are
excluded, as the SLAM would exclude them.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from eval import load_or_make_sc
from lc.config import resolve
from lc.evaluate import gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from lc.model import PlaceNet
from lc.scan_context import ring_key, sc_distance
from rerank import SC_KW, block_ci, rerank

TOP, MAP_FRAMES, K = 5, 15, 25


def candidates(seq, ckpt_path):
    ckpt = torch.load(resolve(ckpt_path), weights_only=False)
    mc = ckpt["config"]["model"]
    model = PlaceNet(dim=mc["dim"], pretrained=False, gem_p=mc["gem_p"]).cuda()
    model.load_state_dict(ckpt["model"])
    cache = resolve(ckpt["config"]["data"]["cache"])
    d = load_seq(cache, seq)
    index = np.load(cache / seq / "index.npz")
    mask = time_gap_mask(d["timestamps"], 30.0)
    allowed = np.asarray(torch.as_tensor(mask).cpu(), dtype=bool)
    descs = load_or_make_sc(cache / seq, index["scan_files"], SC_KW, False, 4)
    e = embed_files(model, d["files"])
    by_model, _ = knn(e, e, top_n=K, mask=mask)
    keys = ring_key(descs)
    kd = np.where(allowed, np.linalg.norm(keys[:, None] - keys[None], axis=2), np.inf)
    by_key = np.argsort(kd, axis=1, kind="stable")[:, :K]
    by_key = np.where(np.isfinite(np.take_along_axis(kd, by_key, 1)), by_key, -1)
    union, _ = rerank(np.concatenate([by_model[:, :K - K // 2], by_key[:, :K // 2]], 1), descs)
    slam, _ = rerank(by_key[:, :10], descs)
    sc5, _ = rerank(by_key, descs)
    return d, index, allowed, descs, union[:, :TOP], slam[:, 0], sc5[:, :TOP]


def run_gicp(work, index, allowed, descs, lists, sample, add=False):
    """lists: (N, k) candidate arrays. add: keep the finished out.csv and run only missing pairs."""
    done = set()
    if add:
        old = np.genfromtxt(work / "out.csv", delimiter=",", names=True)
        done = {(int(r["q"]), int(r["c"])) for r in old}
    T = index["poses"].copy()
    T[:, :3, 3] -= T[0, :3, 3]
    with open(work / "frames.txt", "w") as f:
        for p, M in zip(index["scan_files"], T):
            f.write(p + " " + " ".join(f"{v:.9f}" for v in M[:3].ravel()) + "\n")
    if add:
        qs = sorted({q for q, _ in done})
    elif sample:
        qs = np.random.default_rng(0).choice(np.flatnonzero(lists[-1][:, 0] >= 0), sample, replace=False)
    else:
        qs = np.arange(len(T))
    with open(work / "jobs.txt", "w") as f:
        for q in qs:
            for c in {int(x) for l in lists for x in l[q] if x >= 0 and (q, int(x)) not in done}:
                _, s = sc_distance(descs[q], descs[[c]])
                lo = max(0, min(c - MAP_FRAMES // 2, allowed[q].sum() - MAP_FRAMES))
                near = [j for j in range(lo, min(lo + MAP_FRAMES, len(T))) if allowed[q, j]]
                f.write(f"{q} {c} {np.radians(s[0] * 6.0):.6f} {len(near)} {' '.join(map(str, near))}\n")
    exe = resolve("tools/build/gicp_verify")
    target = "extra.csv" if add else "out.csv"
    subprocess.run(["nice", str(exe), "frames.txt", "jobs.txt", target], cwd=work, check=True)
    if add:
        with open(work / "out.csv", "a") as f:
            f.writelines((work / target).read_text().splitlines(keepends=True)[1:])


def f1max(score, ok, revisit):
    """score: lower = more confident. TP = accepted and correct; recall over all revisits."""
    o = np.argsort(score, kind="stable")
    tp, n = np.cumsum(ok[o]), np.arange(1, len(o) + 1)
    acc = np.isfinite(score[o])
    p, r = tp / n, tp / revisit.sum()
    f = np.where(acc, 2 * p * r / np.maximum(p + r, 1e-9), 0)
    full = np.where(acc & (p >= 0.99), r, 0)
    return f.max(), full.max(), score[o][f.argmax()]


def report(work, d, union, slam, descs):
    xy, yaw = d["xy"], d["yaw"]
    gt = gt_revisits(xy, yaw, d["timestamps"], 5.0, 30.0)
    R = np.genfromtxt(work / "out.csv", delimiter=",", names=True)
    res = {(int(r["q"]), int(r["c"])): r for r in R}
    qs = sorted({q for q, _ in res})
    N = len(xy)
    dist = lambda q, c: np.linalg.norm(xy[q] - xy[c])
    rev = {"all": gt["is_revisit"], "same": gt["direction"] == 1, "reverse": gt["direction"] == 2}
    ran = np.zeros(N, bool); ran[qs] = True
    print(f"{len(res)} alignments, median {np.median(R['ms']):.0f} ms each (one thread), {len(qs)} queries")

    good = np.array([dist(int(r["q"]), int(r["c"])) <= 5 for r in R])
    code = np.array([gt["direction"][int(r["q"])] for r in R])
    print("\nper alignment      n   fitness p10/p50/p90    <0.3   inlier0.5 p10/p50/p90")
    for name, m in (("correct same", good & (code == 1)), ("correct reverse", good & (code == 2)), ("wrong", ~good)):
        a, b = np.percentile(R["fitness"][m], [10, 50, 90]), np.percentile(R["inlier05"][m], [10, 50, 90])
        print(f"{name:16s} {m.sum():5d}  {a[0]:.2f} / {a[1]:.2f} / {a[2]:.2f}   {(R['fitness'][m] < 0.3).mean():.2f}   {b[0]:.2f} / {b[1]:.2f} / {b[2]:.2f}")
    # pose error of correct candidates: GICP pose vs ground truth
    for name, k in (("same", 1), ("reverse", 2)):
        err = []
        for r, g_, c_ in zip(R, good, code):
            if g_ and c_ == k:
                q, c = int(r["q"]), int(r["c"])
                dx, a = xy[q] - xy[c], yaw[c]
                t = np.array([np.cos(a) * dx[0] + np.sin(a) * dx[1], -np.sin(a) * dx[0] + np.cos(a) * dx[1]])
                err.append(np.linalg.norm(t - [r["x"], r["y"]]))
        if err: print(f"position error of correct {name}: p50 {np.median(err):.2f} m, <1 m {np.mean(np.array(err) < 1):.2f}")

    sc = lambda q, c: float(sc_distance(descs[q], descs[[c]])[0][0])
    fit, inl = (lambda q, c: res[q, c]["fitness"]), (lambda q, c: -res[q, c]["inlier05"])
    first = [np.array([u]) if u >= 0 else np.array([], int) for u in union[:, 0]]
    five = [u[u >= 0] for u in union]
    slam1 = [np.array([s]) if s >= 0 else np.array([], int) for s in slam]
    methods = {"SLAM today: SC-10 top 1, SC score": (slam1, sc), "SLAM today: SC-10 top 1, fitness": (slam1, fit),
               "union top 1, SC score": (first, sc), "union top 1, fitness": (first, fit), "union top 1, inlier": (first, inl),
               "union top 5, pick by fitness": (five, fit), "union top 5, pick by inlier": (five, inl)}
    print("\n| method | all | same | reverse | F1max | recall at 99 % precision |\n|---|---|---|---|---|---|")
    hit = {}
    for name, (cs, key) in methods.items():
        ok, score = np.zeros(N, bool), np.full(N, np.inf)
        for q in qs:
            if len(cs[q]):
                v = [key(q, int(c)) for c in cs[q]]
                b = int(np.argmin(v)); score[q] = v[b]; ok[q] = dist(q, cs[q][b]) <= 5
        hit[name] = ok
        f, r99, thr = f1max(score[ran], ok[ran], rev["all"][ran])
        print(f"| {name} | " + " | ".join(f"{ok[m & ran].mean():.3f}" for m in rev.values()) + f" | {f:.3f} | {r99:.3f} |")
    ceil = np.array([any(dist(q, c) <= 5 for c in five[q]) for q in range(N)])
    print("ceiling of 5 candidates: " + ", ".join(f"{k} {ceil[m & ran].mean():.3f}" for k, m in rev.items()))
    if len(qs) > 500:
        for a in ("union top 5, pick by inlier", "union top 5, pick by fitness"):
            for b in ("union top 1, SC score", "SLAM today: SC-10 top 1, SC score"):
                for s in ("all", "reverse"):
                    m = rev[s] & ran
                    x = hit[a][m].astype(float) - hit[b][m]
                    print(f"{a} - {b}, {s}: {x.mean():+.3f} [{block_ci(x)[0]:+.3f}, {block_ci(x)[1]:+.3f}]")


def report_loops(works, thr_from):
    """What the back-end cares about: accepted loops and whether their pose is right.

    A loop is correct if the GICP pose of the query is within 2 m and 5 deg of ground
    truth, whichever candidate it came from (a candidate 7 m away that GICP aligns
    properly is a good loop). Recall = queries with a correct accepted loop, over
    queries that are revisits; a correct loop on a non-revisit is not an error, it
    just does not count. The inlier threshold is the lowest one with >= 99 %
    precision on `thr_from`, then used unchanged on the other sequence.
    """
    thr = {}
    print("\n| seq | rule | accepted | precision | recall all | same | reverse |\n|---|---|---|---|---|---|---|")
    for seq in sorted(works, key=lambda x: x != thr_from):
        work, d, union, slam, sc5, descs = works[seq]
        xy, yaw = d["xy"], d["yaw"]
        gt = gt_revisits(xy, yaw, d["timestamps"], 5.0, 30.0)
        res = {}
        for r in np.genfromtxt(work / "out.csv", delimiter=",", names=True):
            q, c = int(r["q"]), int(r["c"])
            a = yaw[c]
            p = xy[c] + [np.cos(a) * r["x"] - np.sin(a) * r["y"], np.sin(a) * r["x"] + np.cos(a) * r["y"]]
            dy = abs((np.degrees(a + r["yaw"] - yaw[q]) + 180) % 360 - 180)
            res[q, c] = (r["fitness"], r["inlier05"], np.linalg.norm(p - xy[q]) <= 2.0 and dy <= 5.0,
                         float(sc_distance(descs[q], descs[[c]])[0][0]))
        qs = np.array(sorted({q for q, _ in res}))
        ran = np.zeros(len(xy), bool); ran[qs] = True
        one = lambda col: [[int(c)] if c >= 0 else [] for c in col]
        many = lambda a: [[int(c) for c in u if c >= 0] for u in a]

        def pick(cands, key):
            """per query: (best candidate's key value, pose correct)"""
            v, ok = np.full(len(xy), -np.inf), np.zeros(len(xy), bool)
            for q in qs:
                if cands[q]:
                    b = max(cands[q], key=lambda c: key(res[q, c]))
                    v[q], ok[q] = key(res[q, b]), res[q, b][2]
            return v, ok

        def row(rule, acc, ok):
            rec = lambda m: (acc & ok & m & ran).sum() / (m & ran).sum()
            print(f"| {seq} | {rule} | {acc.sum()} | {(acc & ok).sum() / max(acc.sum(), 1):.3f} | {rec(gt['is_revisit']):.3f} | "
                  f"{rec(gt['direction'] == 1):.3f} | {rec(gt['direction'] == 2):.3f} |")

        now = lambda r: -r[0] if r[3] < 0.30 else -np.inf                    # SLAM: SC < 0.30, then fitness
        for rule, c in (("today: SC-10 top 1, fitness < 0.3", one(slam)), ("union top 1, fitness < 0.3", one(union[:, 0]))):
            v, ok = pick(c, now)
            row(rule, v >= -0.3, ok)
        inl = {}
        for rule, c in (("SC-10 top 1, inlier", one(slam)), ("SC-25 top 1, inlier", one(sc5[:, 0])), ("SC-25 top 5, inlier", many(sc5)),
                        ("union top 1, inlier", one(union[:, 0])), ("union top 5, inlier", many(union))):
            v, ok = inl[rule] = pick(c, lambda r: r[1])
            if seq == thr_from:
                o = np.argsort(-v, kind="stable")
                prec = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
                thr[rule] = v[o][np.flatnonzero((prec >= 0.99) & np.isfinite(v[o]))[-1]]
            row(f"{rule} >= {thr[rule]:.2f}", v >= thr[rule], ok)
        # one common threshold (the strictest), so the rules differ only in their candidates
        t = max(thr.values())
        for rule, (v, ok) in inl.items():
            row(f"{rule} >= {t:.2f} (common)", v >= t, ok)
        t = min(thr.values())
        for rule, (v, ok) in inl.items():
            row(f"{rule} >= {t:.2f} (common)", v >= t, ok)
        good = {k: (v >= t) & ok for k, (v, ok) in inl.items()}
        for m_, n_ in ((gt["is_revisit"], "all"), (gt["direction"] == 2, "reverse")):
            for b in ("SC-25 top 5, inlier", "union top 1, inlier"):
                x = good["union top 5, inlier"][m_ & ran].astype(float) - good[b][m_ & ran]
                lo, hi = block_ci(x)
                print(f"  union top 5 - {b}, threshold {t:.2f}, {n_}: {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="DCC01")
    ap.add_argument("--ckpt", default="runs/exp4_cosine/last.pt")
    ap.add_argument("--sample", type=int, default=0, help="only this many random queries (quick check)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--loops", action="store_true", help="loop-level report from the finished DCC01 and KAIST02 runs")
    ap.add_argument("--add-sc", action="store_true", help="with --loops: first align plain SC's top 5 too")
    args = ap.parse_args()
    if args.loops:
        works = {}
        for seq, name in (("KAIST02", "gicp_KAIST02_s800"), ("DCC01", "gicp_DCC01")):
            d, index, allowed, descs, union, slam, sc5 = candidates(seq, args.ckpt)
            if args.add_sc:
                run_gicp(resolve("runs") / name, index, allowed, descs, [sc5], 0, add=True)
            works[seq] = (resolve("runs") / name, d, union, slam, sc5, descs)
        return report_loops(works, "KAIST02")
    work = resolve("runs") / f"gicp_{args.seq}{f'_s{args.sample}' if args.sample else ''}"
    work.mkdir(parents=True, exist_ok=True)
    d, index, allowed, descs, union, slam, _ = candidates(args.seq, args.ckpt)
    if not args.report_only:
        run_gicp(work, index, allowed, descs, [union, slam[:, None]], args.sample)
    report(work, d, union, slam, descs)


if __name__ == "__main__":
    main()
