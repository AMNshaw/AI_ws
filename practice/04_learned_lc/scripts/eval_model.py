"""Evaluate a trained checkpoint on one sequence (single-sequence loop protocol).

    python scripts/eval_model.py --ckpt runs/exp4_cosine/last.pt --seq DCC01 \
        [--val-seq KAIST02]

Same protocol and metrics as scripts/eval.py (Scan Context), so the numbers are
directly comparable. With --val-seq, the F1max threshold is also taken from
that val sequence and applied unchanged to --seq: an honest operating point,
since a deployed detector cannot tune its threshold on the test drive.
Results go to runs/<ckpt run>/test_<SEQ>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from lc.config import resolve
from lc.evaluate import evaluate, format_table, gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from lc.model import PlaceNet


def run_seq(model, cache, seq, true_dist, min_gap_s):
    d = load_seq(cache, seq)
    gt = gt_revisits(d["xy"], d["yaw"], d["timestamps"], true_dist, min_gap_s)
    k = max(25, int(np.ceil(0.01 * len(d["xy"]))))
    e = embed_files(model, d["files"])
    ranked, score = knn(e, e, top_n=k, mask=time_gap_mask(d["timestamps"], min_gap_s))
    res = evaluate(ranked, score, d["xy"], gt, true_dist, k_1pct=int(np.ceil(0.01 * len(d["xy"]))))
    return d, gt, ranked, score, res


def at_threshold(score, ranked, xy, gt, thr, true_dist):
    """Precision / recall per subset when accepting top-1 with score <= thr."""
    ok = (ranked[:, 0] >= 0) & (np.linalg.norm(xy[np.maximum(ranked[:, 0], 0)] - xy, axis=1) <= true_dist)
    acc = score <= thr
    out = {}
    for name, code in (("all", None), ("same", 1), ("reverse", 2)):
        pos = gt["is_revisit"] if code is None else gt["direction"] == code
        tp = int((acc & ok & pos).sum())
        fp = int((acc & ~ok).sum())
        out[name] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(int(pos.sum()), 1), "tp": tp, "fp": fp}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq", default="DCC01")
    ap.add_argument("--val-seq", default=None)
    ap.add_argument("--true-dist", type=float, default=5.0)
    ap.add_argument("--min-gap", type=float, default=30.0)
    args = ap.parse_args()

    ckpt = torch.load(resolve(args.ckpt), weights_only=False)
    mc = ckpt["config"]["model"]
    model = PlaceNet(dim=mc["dim"], pretrained=False, gem_p=mc["gem_p"]).cuda()
    model.load_state_dict(ckpt["model"])
    cache = resolve(ckpt["config"]["data"]["cache"])
    print(f"checkpoint {args.ckpt} (epoch {ckpt['epoch']})")

    d, gt, ranked, score, res = run_seq(model, cache, args.seq, args.true_dist, args.min_gap)
    print(f"\n{args.seq} single-sequence, {len(d['xy'])} keyframes\n" + format_table(res))

    xy, rq = d["xy"], gt["direction"] == 2
    dist = np.where(ranked[:, 0] >= 0, np.linalg.norm(xy[np.maximum(ranked[:, 0], 0)] - xy, axis=1), np.inf)
    within = {X: float((dist[rq] <= X).mean()) for X in (5, 10, 15, 25)}
    print("reverse top-1 within X m: " + "  ".join(f"{X} m {v:.3f}" for X, v in within.items()))

    out = {"ckpt": args.ckpt, "epoch": ckpt["epoch"], "seq": args.seq,
           "metrics": {k: ({kk: vv for kk, vv in v.items() if kk != "pr"} if isinstance(v, dict) else v)
                       for k, v in res.items()},
           "reverse_within_m": within}
    if args.val_seq:
        _, _, _, _, vres = run_seq(model, cache, args.val_seq, args.true_dist, args.min_gap)
        thr = vres["all"]["f1max_thr"]
        op = at_threshold(score, ranked, xy, gt, thr, args.true_dist)
        print(f"\nthreshold from {args.val_seq} F1max: {thr:.3f}, applied to {args.seq}:")
        for k, v in op.items():
            print(f"  {k:8s} precision {v['precision']:.3f}  recall {v['recall']:.3f}  (TP {v['tp']}, FP {v['fp']})")
        out["val_threshold"] = {"val_seq": args.val_seq, "thr": thr, "at_thr": op}

    run = resolve(args.ckpt).parent / f"test_{args.seq}"
    run.mkdir(parents=True, exist_ok=True)
    np.savez(run / "results.npz", ranked=ranked, score=score)
    (run / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {run}")


if __name__ == "__main__":
    main()
