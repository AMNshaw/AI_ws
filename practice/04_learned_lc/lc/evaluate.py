"""Place-recognition evaluation (ROADMAP stage 2).

Two protocols: single-sequence loops (below, test on DCC01) and cross-session
(gt_cross_session: queries from one drive, database = other drives; val on
KAIST03 -> KAIST01/02).

Protocol
  - Query i may only retrieve database frames recorded >= min_gap_s earlier
    (30 s): no "loop" against the frames it was just driving through.
  - A query is a *revisit* if its database holds a frame within true_dist (5 m).
    Recall is computed over revisits only.
  - Top-1 is correct if it lies within true_dist of the query (GT, 2D).

Metrics
  - Recall@K: fraction of revisits whose top-K contains a frame within true_dist.
    Recall@1% uses K = ceil(1% of the sequence length).
  - PR / F1max: sweep a threshold on the top-1 score (lower = more similar) over
    ALL queries. Accepted & correct = TP, accepted & wrong = FP (including
    queries with no revisit at all: any loop accepted there is false).
    Recall = TP / #revisits, so a revisit that is rejected counts as FN.

Direction subsets
  The revisit is labelled by the GT yaw between the query and its nearest
  database frame (within true_dist): same (< 45 deg), reverse (> 135 deg), else
  oblique (intersections). All recalls are also reported per subset.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def yaw_of(poses: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N,) heading of the x-axis in the world frame, rad."""
    return np.arctan2(poses[:, 1, 0], poses[:, 0, 0])


def wrap_deg(a: np.ndarray) -> np.ndarray:
    """Wrap degrees to (-180, 180]."""
    return -((-np.asarray(a) + 180.0) % 360.0 - 180.0)


def db_mask_fn(timestamps: np.ndarray, min_gap_s: float = 30.0):
    """Returns f(i) -> (N,) bool, True for frames >= min_gap_s older than i.

    Timestamps are int64 ns; compare in int64 (see lc/mulran.py)."""
    gap = np.int64(round(min_gap_s * 1e9))
    ts = np.asarray(timestamps, dtype=np.int64)
    return lambda i: ts <= ts[i] - gap


def gt_revisits(xy: np.ndarray, yaw: np.ndarray, timestamps: np.ndarray,
                true_dist: float = 5.0, min_gap_s: float = 30.0) -> dict:
    """For every query: nearest allowed database frame by GT and its direction.

    Returns dict of (N,) arrays:
        nn        index of the GT-nearest database frame (-1 if empty database)
        nn_dist   its 2D distance (inf if none)
        is_revisit nn_dist <= true_dist
        dyaw      wrapped yaw(query) - yaw(nn) in degrees (nan if not a revisit)
        direction 0 = not a revisit, 1 = same, 2 = reverse, 3 = oblique
    """
    N = len(xy)
    mask = db_mask_fn(timestamps, min_gap_s)
    tree = cKDTree(xy)
    nn = np.full(N, -1, dtype=np.int64)
    nn_dist = np.full(N, np.inf)
    for i in range(N):
        allowed = mask(i)
        cand = [j for j in tree.query_ball_point(xy[i], r=true_dist) if allowed[j]]
        if cand:
            d = np.linalg.norm(xy[cand] - xy[i], axis=1)
            nn[i], nn_dist[i] = cand[int(d.argmin())], d.min()
    is_rev = nn_dist <= true_dist
    dyaw = np.full(N, np.nan)
    dyaw[is_rev] = wrap_deg(np.degrees(yaw[is_rev] - yaw[nn[is_rev]]))
    return {"nn": nn, "nn_dist": nn_dist, "is_revisit": is_rev, "dyaw": dyaw,
            "direction": _direction(is_rev, dyaw)}


def _direction(is_rev: np.ndarray, dyaw: np.ndarray) -> np.ndarray:
    direction = np.zeros(len(is_rev), dtype=np.int64)
    a = np.abs(dyaw)
    direction[is_rev & (a < 45)] = 1
    direction[is_rev & (a > 135)] = 2
    direction[is_rev & (a >= 45) & (a <= 135)] = 3
    return direction


def gt_cross_session(q_xy: np.ndarray, q_yaw: np.ndarray, db_xy: np.ndarray, db_yaw: np.ndarray,
                     true_dist: float = 5.0) -> dict:
    """Cross-session protocol: queries from one drive, database = other drives of
    the same place. No time gap needed (different recordings). Same output as
    gt_revisits, with nn indexing the database."""
    nn_dist, nn = cKDTree(db_xy).query(q_xy, distance_upper_bound=true_dist)
    is_rev = np.isfinite(nn_dist)
    nn = np.where(is_rev, nn, -1).astype(np.int64)
    dyaw = np.full(len(q_xy), np.nan)
    dyaw[is_rev] = wrap_deg(np.degrees(q_yaw[is_rev] - db_yaw[nn[is_rev]]))
    return {"nn": nn, "nn_dist": nn_dist, "is_revisit": is_rev, "dyaw": dyaw,
            "direction": _direction(is_rev, dyaw)}


DIRECTIONS = {"all": None, "same": 1, "reverse": 2, "oblique": 3}


def evaluate(ranked: np.ndarray, score: np.ndarray, xy: np.ndarray, gt: dict,
             true_dist: float = 5.0, db_xy: np.ndarray | None = None,
             k_1pct: int | None = None) -> dict:
    """Recall@1, Recall@1%, F1max (+ PR curve) overall and per direction subset.

    Args:
        ranked: (N, K) database indices per query, best first, -1 = none
        score:  (N,) top-1 score, lower = more similar (inf = no database)
        xy:     (N, 2) GT positions of the queries
        gt:     output of gt_revisits / gt_cross_session
        db_xy:  (M, 2) GT positions of the database; None = the queries themselves
                (single-sequence protocol)
        k_1pct: K for Recall@1%; default ceil(1% of the database size)
    """
    N = len(xy)
    db_xy = xy if db_xy is None else db_xy
    k1pct = k_1pct or max(1, math.ceil(0.01 * len(db_xy)))
    if ranked.shape[1] < k1pct:
        raise ValueError(f"need top-{k1pct} for Recall@1%, got {ranked.shape[1]}")

    valid = ranked >= 0
    d = np.where(valid, np.linalg.norm(db_xy[np.where(valid, ranked, 0)] - xy[:, None], axis=2),
                 np.inf)
    hit = d <= true_dist                                      # (N, K)
    top1_ok = hit[:, 0]
    rev = gt["is_revisit"]

    out = {"k_1pct": k1pct, "n_queries": N}
    for name, code in DIRECTIONS.items():
        sub = rev if code is None else gt["direction"] == code
        n = int(sub.sum())
        r = {"n": n,
             "recall@1": float(top1_ok[sub].mean()) if n else float("nan"),
             "recall@1%": float(hit[sub, :k1pct].any(1).mean()) if n else float("nan")}
        # PR over all queries; for a subset, positives are only that subset's revisits
        # and false positives still come from every query (what a detector would see).
        pr = pr_curve(score, top1_ok, sub, rev)
        r["f1max"], r["f1max_thr"] = pr["f1max"], pr["f1max_thr"]
        r["pr"] = pr
        out[name] = r
    return out


def pr_curve(score: np.ndarray, top1_ok: np.ndarray, positives: np.ndarray,
             revisits: np.ndarray) -> dict:
    """Precision/recall when accepting top-1 matches with score <= threshold.

    TP = accepted & correct & query in `positives`.
    FP = accepted & not correct (any query). Correct matches of revisits outside
    `positives` (other direction subsets) are ignored, neither TP nor FP.
    """
    finite = np.isfinite(score)
    thr = np.unique(score[finite])
    order = np.argsort(score[finite], kind="stable")
    s = score[finite][order]
    tp_inc = (top1_ok & positives)[finite][order]
    fp_inc = (~top1_ok)[finite][order]
    # cumulative counts at each distinct threshold (last index with score <= thr)
    last = np.searchsorted(s, thr, side="right") - 1
    tp = np.cumsum(tp_inc)[last]
    fp = np.cumsum(fp_inc)[last]
    n_pos = max(int(positives.sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    best = int(f1.argmax()) if len(f1) else 0
    return {"thr": thr, "precision": precision, "recall": recall, "f1": f1,
            "f1max": float(f1[best]) if len(f1) else 0.0,
            "f1max_thr": float(thr[best]) if len(thr) else float("nan")}


def format_table(res: dict) -> str:
    lines = [f"| subset | n | R@1 | R@1% (top-{res['k_1pct']}) | F1max | thr |",
             "|---|---|---|---|---|---|"]
    for name in DIRECTIONS:
        r = res[name]
        lines.append(f"| {name} | {r['n']} | {r['recall@1']:.3f} | {r['recall@1%']:.3f} "
                     f"| {r['f1max']:.3f} | {r['f1max_thr']:.3f} |")
    return "\n".join(lines)
