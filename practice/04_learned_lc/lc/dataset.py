"""Training data: BEV dataset over pooled label files, and the PK batch sampler.

A batch = P places x K frames. The sampler only decides WHICH frames go into a
batch; it guarantees every anchor has K-1 positives next to it. Who is a
positive / negative of whom is decided later in the loss from GT distances
(lc/loss.py), not from the group a frame was sampled in.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

NS_PER_S = 1_000_000_000


class LabelPool:
    """Several cache/labels/<name>.npz files concatenated into one global index.

    All MulRan sequences share one UTM frame (KAIST and Riverside are ~30 m apart
    at their closest), so GT distances between pools are real distances and
    no extra "place id" is needed. CSR neighbor lists are shifted by each
    file's offset so that every index is global.
    """

    def __init__(self, cache: Path, names: list[str]):
        seqs, seq_id, frame, ts, xy = [], [], [], [], []
        pos_ptr, pos_idx, nn_ptr, nn_idx = [np.zeros(1, np.int64)], [], [np.zeros(1, np.int64)], []
        n_off = 0
        for name in names:
            lab = np.load(cache / "labels" / f"{name}.npz")
            n = len(lab["seq_id"])
            seq_id.append(lab["seq_id"] + len(seqs))       # global sequence id
            seqs.extend(lab["seqs"].tolist())
            frame.append(lab["frame"])
            ts.append(lab["timestamps"])
            xy.append(lab["xy"])
            pos_ptr.append(lab["pos_ptr"][1:] + pos_ptr[-1][-1])
            pos_idx.append(lab["pos_idx"] + n_off)
            nn_ptr.append(lab["nonneg_ptr"][1:] + nn_ptr[-1][-1])
            nn_idx.append(lab["nonneg_idx"] + n_off)
            n_off += n
        self.seqs = seqs
        self.seq_id = np.concatenate(seq_id)
        self.frame = np.concatenate(frame)
        self.timestamps = np.concatenate(ts)           # int64 ns
        self.xy = np.concatenate(xy)                   # float64 UTM
        self.pos_ptr, self.pos_idx = np.concatenate(pos_ptr), np.concatenate(pos_idx)
        self.nn_ptr, self.nn_idx = np.concatenate(nn_ptr), np.concatenate(nn_idx)

    def __len__(self):
        return len(self.seq_id)

    def positives(self, i: int) -> np.ndarray:
        return self.pos_idx[self.pos_ptr[i]:self.pos_ptr[i + 1]]

    def non_negatives(self, i: int) -> np.ndarray:
        """Frames within neg_dist of i (including i)."""
        return self.nn_idx[self.nn_ptr[i]:self.nn_ptr[i + 1]]

    def positive_tiers(self, i: int, min_gap_s: float = 30.0) -> list[np.ndarray]:
        """Positives of i split by how useful they are, best first:
        0: another sequence (cross-session), 1: same sequence >= min_gap_s apart
        (a revisit), 2: same pass (temporally adjacent, easy)."""
        p = self.positives(i)
        cross = self.seq_id[p] != self.seq_id[i]
        gap = np.abs(self.timestamps[p] - self.timestamps[i]) >= int(min_gap_s * NS_PER_S)  # int64
        return [p[cross], p[~cross & gap], p[~cross & ~gap]]


class BevDataset(Dataset):
    """Frame i of the pool -> its BEV image and GT position."""

    def __init__(self, cache: Path, pool: LabelPool):
        self.pool = pool
        # one index.npz read per sequence, not per frame
        stamps = {k: np.load(cache / s / "index.npz")["timestamps"] for k, s in enumerate(pool.seqs)}
        self.files = [cache / pool.seqs[s] / "bev" / f"{stamps[s][f]}.npy"
                      for s, f in zip(pool.seq_id, pool.frame)]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        bev = np.load(self.files[i])                     # float16: cast on the GPU (half the copy)
        return {
            "bev": torch.from_numpy(bev),                       # (3, H, W) float16
            "xy": torch.from_numpy(self.pool.xy[i].copy()),     # (2,) float64: keep, UTM
            "index": i,
            "seq_id": int(self.pool.seq_id[i]),
        }


class PKSampler(Sampler):
    """Yields batches of P anchors x K frames as lists of global indices.

    Per epoch:
      1. eligible anchors = frames with >= K-1 positives that are not from the
         same pass (tier 0 or 1); shuffle them.
      2. fill a batch greedily: accept a frame as anchor only if it is > neg_dist
         from every anchor already in this batch (looked up in the non-negative
         lists, no distance computation); skipped frames wait for a later batch.
      3. each anchor gets K-1 positives, best tier first, random within a tier.
    Anchors are > neg_dist apart, so a positive (< pos_dist from its anchor)
    can never be picked twice in one batch as long as neg_dist >= 2 * pos_dist.

    pair_dist=(lo, hi): hard negatives. Every accepted anchor A brings a partner
    anchor A' that is lo-hi m away (same road), so the batch holds P/2 pairs of
    nearby places. Random places are almost never 10-40 m apart (0.8% of
    cross-group pairs), so without this the model never has to separate a
    frame 13 m away. With lo >= neg_dist + 2 * pos_dist every frame of A's group
    is a negative of every frame of A''s group (none falls in the ignore zone).
    """

    def __init__(self, pool: LabelPool, P: int = 16, K: int = 4, min_gap_s: float = 30.0,
                 seed: int = 0, use_same_pass: bool = False,
                 pair_dist: tuple[float, float] | None = None):
        self.pool, self.P, self.K = pool, P, K
        self.min_gap_s, self.seed, self.epoch = min_gap_s, seed, 0
        self.use_same_pass = use_same_pass
        self.tiers = [pool.positive_tiers(i, min_gap_s) for i in range(len(pool))]
        good = np.array([len(t[0]) + len(t[1]) for t in self.tiers])
        self.eligible = np.flatnonzero(good >= K - 1)
        self.pair_dist = pair_dist
        if pair_dist is not None:
            from scipy.spatial import cKDTree
            lo, hi = pair_dist
            is_elig = np.zeros(len(pool), dtype=bool)
            is_elig[self.eligible] = True
            tree = cKDTree(pool.xy)
            self.partners = []           # per frame: eligible frames lo..hi m away
            for i, row in enumerate(tree.query_ball_point(pool.xy, r=hi)):
                row = np.asarray(row, dtype=np.int64)
                d = np.linalg.norm(pool.xy[row] - pool.xy[i], axis=1)
                self.partners.append(row[(d >= lo) & is_elig[row]])

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.eligible) // self.P

    def _positives_for(self, a: int, rng: np.random.Generator) -> list[int]:
        need, out = self.K - 1, []
        tiers = self.tiers[a] if self.use_same_pass else self.tiers[a][:2]
        for t in tiers:
            take = min(need - len(out), len(t))
            out.extend(rng.choice(t, take, replace=False).tolist())
            if len(out) == need:
                break
        return out

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        pending = list(rng.permutation(self.eligible))
        blocked = np.zeros(len(self.pool), dtype=bool)
        used = np.zeros(len(self.pool), dtype=bool)      # partners taken this epoch
        for _ in range(len(self)):
            anchors, keep = [], []
            for a in pending:
                if len(anchors) < self.P and not blocked[a] and not used[a]:
                    anchors.append(a)
                    blocked[self.pool.non_negatives(a)] = True
                    if self.pair_dist is not None and len(anchors) < self.P:
                        c = self.partners[a]
                        c = c[~blocked[c] & ~used[c]]
                        if len(c):
                            b = int(rng.choice(c))
                            anchors.append(b)
                            used[b] = True
                            blocked[self.pool.non_negatives(b)] = True
                elif not used[a]:
                    keep.append(a)
            for a in anchors:                       # unblock for the next batch
                blocked[self.pool.non_negatives(a)] = False
            if len(anchors) < self.P:               # ran out of far-apart anchors
                return
            pending = keep
            batch = []
            for a in anchors:
                batch.append(int(a))
                batch.extend(self._positives_for(a, rng))
            yield batch
